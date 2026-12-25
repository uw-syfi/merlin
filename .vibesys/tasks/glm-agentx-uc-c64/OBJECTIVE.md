# GLM-5.3-Flash on Trainium2, SemiAnalysis AgentX (uncapped corpus) — the Pareto frontier at concurrency 64

Raise the AgentX serving throughput per chip and the P90 per-user speed at concurrency 64 of merlin's GLM-5.3-Flash engine (`merlin.serving.glm5_flash`) for `zai-org/GLM-5.3-Flash`
(FP8 checkpoint, revision `46a050b`) on one trn2.48xlarge: up to 16 Trainium2 chips (64 LNC2 logical NeuronCores, 4
per chip), plus host CPU and DRAM. The service may run on **8 or 16 chips**; the headline divides by the chips it
actually uses, audited by the evaluator (4 x chips full-model engines, one per logical core, covering exactly that
many whole chips; every other chip's device memory must stay idle while the service runs).

**Workload.** SemiAnalysis AgentX: multi-turn agentic coding traces replayed by the SemiAnalysis harness
(`agentx-harness==1.0.13`, scenario `agentx`) on the **uncapped** corpus `semianalysisai/cc-traces-weka-062126`
(revision `23f152f6`, the variant InferenceX replays for GLM-5.3-Flash): 393 traces, 98,827 requests, 21.6 G input
tokens; per-request input median ~142k, mean ~219k, p90 ~550k, max 989,824 tokens (its builder caps input at
990,016); 30% of requests exceed 262,144 tokens and 11% exceed 524,288; median output ~444 tokens, p99 ~9.3k.
~95% of prompt tokens are a prefix of the session's previous prompt. Each request re-sends the whole session history
(`/v1/chat/completions`, streaming, `ignore_eos`, no temperature); subagents fan out inside their parent's lane, so
more than C requests can be in flight. Trace think times are replayed (idle capped at 300 s per tree and 10 s
system-wide). Numbers from this task are the ones comparable to the published GLM-5.3-Flash AgentX curve.

**Goal: a point on the Pareto frontier against 8x H200.** The yardstick is the README's AgentX panel
(`docs/assets/glm5_flash_pareto.svg`): P90 interactivity against tokens per USD, Trn2 at $0.58 per chip-hour, 8x H200
(SGLang) as published by SemiAnalysis InferenceX. H200 points (P90 tok/s/user, M tok/$): (61.5, 56.3), (78.8, 52.8),
(92.4, 44.1), (115.2, 27.5), (147.9, 23.6), (168.3, 18.8), (234.7, 10.7), (242.1, 7.2). No H200 point may be at least
as good on both axes. In practice that means one of:
- **more than 56.3M tok/$, i.e. more than 9,071 tok/s/chip**, at any P90; or
- P90 above 61.5 tok/s/user with more than 52.8M tok/$ (8,507 tok/s/chip); above 78.8 with more than 44.1M (7,105); and
  so on along the curve.
Starting reference (another task, 900 s window, C = 32, so not comparable): 6,397 tok/s/chip, 39.7M tok/$, P90 44.4.

**Objectives** (a [pareto] pair, both max):
- `agentx_uc_c64_tput_per_chip` (tok/s/chip): total (input + output) tokens/s of one harness run at concurrency 64
  against a fresh service, divided by the audited chip count (8 or 16); input counts `usage.prompt_tokens`, so
  prefix-cache hits count as input (InferenceX divides the same total by physical GPUs). tok/$ = this x 3600 / 0.58.
- `agentx_uc_c64_p90_intvty` (tok/s/user): 1000 / p90 TPOT ms over the profiled requests, TPOT per request = (latency -
  TTFT) / (OSL - 1).

Throughput is the first axis to push (the nearest way onto the frontier); a commit that gains one objective and loses the
other is a `tradeoff` and goes to the frontier list, never to the result branch. Both are 0 unless the run is
`submission_valid`, has no request errors and no context overflows, and (with MTP) its committed / verify_steps is within
2% of the fixed AL. Reported alongside (not scored): `mtok_per_usd`, `on_frontier_vs_h200` (1 when no H200 point is at
least as good on both axes), median interactivity, the harness's E2E-normalized interactivity p75 / p90 (TTFT included),
median and p90 TTFT, output throughput, request count, `chips_used`. SemiAnalysis shows p90 TTFT beside its curve, so
report it with every result: TTFT is not scored, but a gain bought with a much worse p90 TTFT must be said plainly.

**One sample** (`objectives.toml`: 1 sample) follows SemiAnalysis's published AgentX settings
(https://inferencex.semianalysis.com/infx/agentx/methodology, read 2026-12-24): service launch, then `agentx profile
--concurrency 64 --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42 --num-dataset-entries 393
--benchmark-duration 3600 --benchmark-grace-period 30`. The harness warms up first (each of the 64 lanes jumps to a
seeded point 25-75% into its trace and sends that turn with its full history, then 10 cache-pressure requests per lane
with 1 output token; excluded from metrics), then profiles for one hour, the window SemiAnalysis reports (900 s is only
the harness's validity minimum). All 393 sessions are loaded. The harness's 1,800 s warm-up grace
starts when the last warm-up request is sent and covers only the drain after it, so a warm-up longer than 1,800 s is
valid; a drain past the grace, or one failed warm-up request on a session's root stream, aborts the run.

**Base:** the commit that adds this task: merlin main plus integration E2 (#215) and a profile `AGENTX_UC_C64` that
serves AGENTX_UC_C32's 8P:8D deployment at concurrency 64. The task is run by the shared evaluator
`.vibesys/evaluators/glm5-flash/` (unchanged, pinned by `evaluator.lock`) through this directory's
`evaluator/c64_evaluate.py`, which sets the one-hour window and the second objective (`c64.json`). `task.json` names the
profile, its chip counts and the measurement settings. Results are not comparable with glm-agentx-uc-c32's (another
concurrency, window and session count).

**Scope:** `merlin/serving/glm5_flash/**` except `merlin/serving/glm5_flash/reference/**` (the FP32 reference model the
oracle records come from). Everything else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**` (the task
directories and the shared evaluator with its oracle records). Layout, buckets, slots, cache design, offload and
scheduling may change; the service reports the keys `.vibesys/evaluators/glm5-flash/CONTRACT-agentx.md` lists, with
profile `AGENTX_UC_C64`, `bench_concurrency` 64, `max_context >= 1048576` and `chips` 8 or 16.

The profile AGENTX_UC_C32 must keep working: a change for C64 that alters it says so in its commit.

**Correct:** `.vibesys/evaluators/glm5-flash/CONTRACT-agentx.md` holds in full. In short: FP8 block-scaled weights, BF16 activations, BF16 KV /
latent / indexer caches only, fp32 KDA state; the model's own layers and selection, over the whole context (no
windows, sinks or truncation); greedy outputs match the FP32 oracle prefixes at 16k / 64k / 200k context; a reused
prefix gives the same answers as no reuse (follow-up turn, mid-turn divergence, after eviction); no cross-session
leaks ([rid:]-only twins, concurrent passkeys); deterministic; beyond 256k, answer-checked retrieval: a needle at
~400k tokens, its follow-up turn (must reuse the ~400k prefix: TTFT <= 0.5 x cold, and must answer a needle from turn
1's far context), a needle and a pass key at ~900k tokens; overflow (including a prompt of exactly max_context + 1
tokens) -> HTTP 400 "maximum context". Placement-dependent rounding drift is accepted when the protected check
passes; cross-request leaks fail.

**Rules:** prefix caching within a sample is the point; caching or keeping anything across samples (each sample is a
fresh launch) is forbidden, and so is special-casing trace ids, `[rid:]` markers, the corpus, the harness or its
request headers. Host-memory offload is allowed (host DRAM of the one node; SemiAnalysis caps it at 3 TB). No device work on a chip outside the declared and audited ones. No
serving engine other than `merlin.serving.glm5_flash` executes, and no new import from vllm, vllm_neuron, sglang or tensorrt_llm. MTP
per the SemiAnalysis protocol (fixed AL table, synthetic acceptance in measure, real acceptance in check). No change
to the evaluator, the oracle records or the task. Never purge the Neuron compile cache (`/opt/neuron-compile-cache` =
`/vibesys/cache`).

**Device work:** measure and profile kernels through `vibesys-cli submit command <commit> --image harness --gpus N --
<argv>`. A full check needs `--gpus 64`; a measure takes the whole pool alone.

## Capabilities a passing engine needs (merlin's base has them)

1. Profile `AGENTX_UC_C64` with `bench_concurrency` 64, `max_context >= 1048576` and an audited `chips` 8 or 16: paged /
   blocked DSA latent + indexer caches, context buckets or bucket-free kernels to 1M, sparse (top-2048) prefill and
   decode attention and a blocked indexer over the whole 1M context; the CP-8 striped DSA arena (or another sharded
   cache) is mandatory: ~19.2 KB per token per DSA-cache copy means ~20 GB for one 1M-token sequence.
2. HBM / host capacity: 64 concurrent sessions of up to ~990k tokens (mean ~219k) on 8 or 16 chips:
   ~64 x 219k x 19.2 KB ~ 270 GB of live DSA cache per copy at the mean, more at the tail, plus KDA snapshots and
   evicted prefixes; shard the cache (context / sequence parallel, DP attention) and keep cold pages in host DRAM.
   On 8 chips the per-chip score doubles for the same total, so 8 chips pays off only if the total stays above half.
3. Greedy for a request without temperature; HTTP 400 with "maximum context" on overflow (exactly max_context + 1
   prompt tokens included); usage with the full prompt count.
4. Prefix reuse keyed on token prefixes: prompt KV / latent / indexer pages + fp32 KDA state snapshots at the end of
   each prompt, longest-prefix match, fallback on divergence (~10% of turns), eviction and reload (host offload),
   never across different prefixes; a ~400k follow-up turn must come back in well under half the cold TTFT.
5. Continuous admission (chunked prefill interleaved with decode); several requests in flight even at C = 1
   (subagents); deep warm-up turns (up to ~990k tokens, cold),
   the last of them drained within the harness's 1800 s warm-up grace.
6. Retrieval quality at depth: exact needle / pass-key answers at ~400k and ~900k tokens (no FP32 oracle exists this
   deep; precision shortcuts that lose far context fail these cases).
7. Performance at depth: chunked prefill of 500k-990k-token cold prompts, decode attention and indexer over
   100k-990k contexts; MTP verify at depth (optional).
