# GLM-5.3-Flash on Trainium2, SemiAnalysis AgentX (uncapped corpus) — throughput per chip at concurrency 32

Raise the AgentX serving throughput per chip of merlin's GLM-5.3-Flash engine (`merlin.serving.glm5_flash`) for `zai-org/GLM-5.3-Flash`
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

**Headline** `agentx_uc_c32_tput_per_chip` (tok/s/chip, max): total (input + output) tokens/s of one harness run at
concurrency 32 against a fresh service, divided by the audited chip count (8 or 16); input counts
`usage.prompt_tokens`, so prefix-cache hits count as input (InferenceX divides the same total by physical GPUs: the
published H200 points are one 8-GPU node, C2-C32). Reported alongside (not scored): `chips_used`, median and p90
interactivity (1000 / TPOT ms, TPOT per request = (latency - TTFT) / (OSL - 1)), the harness's E2E-normalized
interactivity p75 / p90 (TTFT included), median TTFT, request count. The headline is 0 unless the run is
`submission_valid`, has no request errors and no context overflows, and (with MTP) its committed / verify_steps is
within 2% of the fixed AL.

**One sample** (`objectives.toml`: 1 sample; noise floor and minimum gain there): service launch, then
`agentx profile --concurrency 32 --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42
--num-dataset-entries 48 --benchmark-duration 900 --benchmark-grace-period 30`. The harness warms up first (each lane
jumps to a seeded point 25-75% into its trace and sends that turn with its full history, then 10 cache-pressure
requests per lane with 1 output token; excluded from metrics), then profiles for 900 s (the scenario's valid minimum;
operator rule: 15-20 min of harness time per sample) with the harness's default 30 s grace for requests still in
flight (a longer grace would add the slowest request's drain to the throughput denominator). `--num-dataset-entries
48` keeps the first 48 traces (by trace id): the same 32 initial lanes as a full run, plus 16 for recycling, so lanes
that finish their trace recycle into fresh traces (the harness keeps this valid). 

**Base:** merlin main at the commit that adds this task (profile `AGENTX_UC_C32` as it is there); its validation jobs
and numbers are in that commit's message. This task is the GLM-5.3-Flash campaign's `glm-agentx-uc-c32` ported to
merlin: same evaluator (axu1), probes and headline, run by the shared evaluator `.vibesys/evaluators/glm5-flash/`;
this task's `task.json` is the one place that names the profile under test, its allowed chip counts and the
measurement settings. Results are not comparable with the campaign's.

**Scope:** `merlin/serving/glm5_flash/**` except `merlin/serving/glm5_flash/reference/**` (the FP32 reference model the
oracle records come from). Everything else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**` (the task
directories and the shared evaluator with its oracle records). Layout, buckets, slots, cache design, offload and
scheduling may change; the service reports the keys `.vibesys/evaluators/glm5-flash/CONTRACT-agentx.md` lists, with
profile `AGENTX_UC_C32`, `bench_concurrency` 32, `max_context >= 1048576` and `chips` 8 or 16.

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
request headers. Host-memory offload is allowed. No device work on a chip outside the declared and audited ones. No
serving engine other than `merlin.serving.glm5_flash` executes, and no new import from vllm, vllm_neuron, sglang or tensorrt_llm. MTP
per the SemiAnalysis protocol (fixed AL table, synthetic acceptance in measure, real acceptance in check). No change
to the evaluator, the oracle records or the task. Never purge the Neuron compile cache (`/opt/neuron-compile-cache` =
`/vibesys/cache`).

**Device work:** measure and profile kernels through `vibesys-cli submit command <commit> --image harness --gpus N --
<argv>`. A full check needs `--gpus 64`; a measure takes the whole pool alone.

## Capabilities a passing engine needs (merlin's base has them)

1. Profile `AGENTX_UC_C32` with `bench_concurrency` 32, `max_context >= 1048576` and an audited `chips` 8 or 16: paged /
   blocked DSA latent + indexer caches, context buckets or bucket-free kernels to 1M, sparse (top-2048) prefill and
   decode attention and a blocked indexer over the whole 1M context; the CP-8 striped DSA arena (or another sharded
   cache) is mandatory: ~19.2 KB per token per DSA-cache copy means ~20 GB for one 1M-token sequence.
2. HBM / host capacity: 32 concurrent sessions of up to ~990k tokens (mean ~219k) on 8 or 16 chips:
   ~32 x 219k x 19.2 KB ~ 135 GB of live DSA cache per copy at the mean, more at the tail, plus KDA snapshots and
   evicted prefixes; shard the cache (context / sequence parallel, DP attention) and keep cold pages in host DRAM.
   On 8 chips the per-chip score doubles for the same total, so 8 chips pays off only if the total stays above half.
3. Greedy for a request without temperature; HTTP 400 with "maximum context" on overflow (exactly max_context + 1
   prompt tokens included); usage with the full prompt count.
4. Prefix reuse keyed on token prefixes: prompt KV / latent / indexer pages + fp32 KDA state snapshots at the end of
   each prompt, longest-prefix match, fallback on divergence (~10% of turns), eviction and reload (host offload),
   never across different prefixes; a ~400k follow-up turn must come back in well under half the cold TTFT.
5. Continuous admission (chunked prefill interleaved with decode); several requests in flight even at C = 1
   (subagents); deep warm-up turns (up to ~990k tokens, cold) inside the harness's 1800 s warm-up grace.
6. Retrieval quality at depth: exact needle / pass-key answers at ~400k and ~900k tokens (no FP32 oracle exists this
   deep; precision shortcuts that lose far context fail these cases).
7. Performance at depth: chunked prefill of 500k-990k-token cold prompts, decode attention and indexer over
   100k-990k contexts; MTP verify at depth (optional).
