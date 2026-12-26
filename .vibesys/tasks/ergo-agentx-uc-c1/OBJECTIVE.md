# Ergo on Trainium2, SemiAnalysis AgentX (uncapped corpus): the Pareto frontier at concurrency 1

Raise the AgentX throughput per chip and the P90 per-user speed at concurrency 1 of merlin's Ergo engine
(`merlin.serving.ergo`, profile `C1`) for `Amazon-FMR/Ergo` (revision `746d7568`) on one trn2.48xlarge: 16 Trainium2
chips (64 logical NeuronCores, all used: the experts alone need more than 8 chips' HBM), plus host CPU and DRAM.

**Workload.** SemiAnalysis AgentX: multi-turn agentic coding traces replayed by the SemiAnalysis harness
(`agentx-harness==1.0.13`, scenario `agentx`) on the uncapped corpus `semianalysisai/cc-traces-weka-062126` (revision
`23f152f6`): 393 traces, 98,827 requests; input median ~142k, mean ~219k, p90 ~550k, at most 990,016 tokens; output
median 444, p99 9.3k. ~95% of prompt tokens repeat the session's previous prompt. Each request re-sends the whole
history (`/v1/chat/completions`, streaming, `ignore_eos`, no temperature). Subagents fan out inside their parent's
lane, so more than 1 request can be in flight. The slow tail of this task comes from those moments.

**Goal: a point on the Pareto frontier against H200 and H100.** Published points (SemiAnalysis InferenceX, vLLM, FP4 +
DSpark; `docs/assets/ergo_agentx_pareto.svg`), as P90 tok/s/user, M tok/$ and the tok/s/chip that gives the same tok/$
at $0.58 per Trn2 chip-hour:

| GPU point | H200 | H100 |
|---|---|---|
| C1 | 123.3, 4.62M (744) | 112.7, 2.08M (335) |
| C4 | 97.7, 8.41M (1,355) | 87.2, 4.04M (651) |
| C8 | 54.5, 13.38M (2,156) | 56.7, 6.74M (1,086) |
| C16 | 15.9, 14.37M (2,315) | 36.2, 10.65M (1,716) |

A point is on the frontier when no published point is at least as good on both axes.

**Starting reference**, the last one-hour run of this profile (job j1049): 391.9 tok/s/chip (2.43M tok/$), P90 11.5,
median 46.7. It is not a sample of this task: it loaded 8 sessions (`--num-dataset-entries 8`) and waited 600 s for
late requests instead of 30 s. The harness plays sessions in corpus order and the run reached only the 4th, so the
8-session cap did not change its requests; without its 4 late requests the P90 is 11.8. Measure the base first.

**Subagents decide the P90.** In j1049 the first subagent request came 1,612 s into the window. Up to then the P90 was
33.7; over the whole hour it was 11.5 (105 main-agent requests alone 33.7, the 33 subagent requests alone 7.4). A
shorter window hides this, so do not judge a change by one.

## Objectives

A [pareto] pair, both max, defined as in glm-agentx-uc-c64:
- `agentx_uc_c1_tput_per_chip` (tok/s/chip): total (input + output) tokens/s of one harness run / 16. Input counts
  `usage.prompt_tokens`, so prefix-cache hits count as input. tok/$ = this x 3600 / 0.58.
- `agentx_uc_c1_p90_intvty` (tok/s/user): 1000 / p90 TPOT ms, TPOT = (latency - TTFT) / (OSL - 1), over **every**
  profiled request of the full 3,600 s window. Subagent requests count like any other: InferenceX's aggregation
  (`infx/results/agentic/request_metrics.py`) and the harness never look at the agent's depth.

Both are 0 unless the run is `submission_valid` with no request errors and no context overflows. A commit that gains
one objective and loses the other is a `tradeoff`: it goes to the frontier list, never to the result branch. Reported
beside them, not scored: `mtok_per_usd`, `on_frontier_vs_h200`, `on_frontier_vs_h100`, median and p90 TTFT, median and
end-to-end interactivity, output throughput, request count, subagent requests, the main agent's own P90, tolerated
errors. TTFT is not scored; say it plainly when a gain was bought with a much worse p90 TTFT.

## One sample

SemiAnalysis's published AgentX settings (inferencex.semianalysis.com/infx/agentx/methodology, read 2026-12-26), the
same as glm-agentx-uc-c64's: a fresh launch, then `agentx profile --concurrency 1 --public-dataset
semianalysis_cc_traces_weka_062126 --random-seed 42 --num-dataset-entries 393 --benchmark-duration 3600
--benchmark-grace-period 30`. The harness warms up first (each lane starts at a seeded point 25-75% into its trace,
then 10 requests per lane with 1 output token; excluded from the metrics), then profiles for one hour. No
`--unsafe-override`. The 30 s grace is the harness's default. At concurrency 1 one long request in flight at the end
can leave the last 180 s without a finished response, and the harness then voids the run (its 95% coverage rule):
measure again if that happens. One sample per measure. The noise floors in `objectives.toml` are provisional: set them
from two samples of the base.

What Ergo needs that GLM does not:
- the tokenizer and chat template of `Amazon-FMR/Ergo` (from the pinned checkpoint), and its output parsing: reasoning
  up to `<ctrl2>`, tool calls between `<ctrl3>` and `<ctrl4>`;
- one tolerated request error: the harness reports "No responses with actual content" when a reply of 1-2 tokens holds
  only control tokens, which stream no text. At most max(2, 0.5%) of the profiled requests, each tied to a corpus
  request with an output of at most 2 tokens; reported as `tolerated_tiny_no_content_errors`. glm-agentx-uc-c64
  tolerates none;
- real speculative acceptance instead of a fixed acceptance length ("Known gaps" below).

## Scope

`merlin/serving/ergo/**` except `merlin/serving/ergo/reference/**` (the CPU fp32 reference the golden records come
from). Everything else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**`. Layout, kernels, buckets, KV
pools, prefix cache, host offload and scheduling may change. The service keeps profile `C1` with `bench_concurrency`
1, `max_context` 1,048,576, `chips` 16. The other profile (`C32`) must keep working: a change that alters it says so
in its commit. New pre-derived weight files need a new pin from the task author; until then derive them during the
launch.

## Precision

As main stands. **Nothing may go lower, anywhere, without the user's approval.**

| Part | Today, profile `C1` |
|---|---|
| Routed expert weights | FP8 E4M3 with per-channel power-of-two scales (`fp8-row-kn`) |
| Every other weight | as published (BF16; fp32 where published so) |
| Activations | BF16 matmul operands; residual stream, norms, softmax and router in fp32 |
| KV, 48 sliding-window layers | BF16 |
| KV, 16 global layers | BF16 |
| MoE combine across ranks | BF16 in prefill, fp32 in decode |
| Drafter (`Amazon-FMR/Ergo-dspark`) | BF16 weights and BF16 draft KV, attention window 32,768 tokens (as trained) |

Offloaded KV pages keep their stored precision. FP8 on the sliding-window layers' KV, an FP8 attention query, 4-bit KV,
FP8 or FP4 activations and any further rounding of a weight are not allowed. Raising a precision is allowed.

## Correct

`.vibesys/evaluators/ergo/CONTRACT-agentx.md` holds in full. In short: the model's own layers over the whole context;
greedy output within the tiered gates of the CPU fp32 reference, teacher-forced and free-running; the same answers with
and without prefix reuse, after eviction, and in a full batch; no leak between requests, **padding rows included** (the
`padded` group asks prompts with a padded last chunk alone and in batches of 4, over other requests' leftovers);
retrieval at ~400k and ~900k tokens; deterministic; HTTP 400 "maximum context" on overflow.

## Rules

- Prefix caching within a sample is the point. Keeping anything across samples is forbidden, and so is special-casing
  trace ids, `[rid:]` markers, the corpus, the harness, or the check's prompts.
- Zeroing or scrubbing buffers only to pass the `padded` group is a violation; no kernel may read another request's
  rows.
- Speculative decoding: exact greedy verification only, drafts only from the pinned drafter and the request's own
  tokens.
- Host-memory offload is allowed, within this node's DRAM (SemiAnalysis caps it at 3 TB). The evaluator stops a
  service that leaves less than 64 GiB available.
- No other serving engine (vllm, vllm_neuron, sglang, tensorrt_llm, neuronx_distributed_inference) is imported.
- No static expert placement tuned on traffic (InferenceX's Ergo policy forbids static EPLB).
- Never purge the Neuron compile cache.

## Known gaps to SemiAnalysis's rules

Main's configuration, compared with InferenceX's Ergo precision policy (`inferencex-e2e/docs/MODELS.md` in
SemiAnalysisAI/InferenceX at `dc3e0018`) and its AgentX methodology page. Whether to close them is the user's decision;
until then results of this task carry these caveats.

1. **Acceptance length.** AgentX speed runs force a golden acceptance length per draft length (this drafter: 3.06
   tokens per step at 3 drafted tokens, 3.96 at 6). This engine runs real acceptance on the synthetic payload.
2. **Expert weights** "must match native MXFP4". The served values are the MXFP4 values re-encoded in FP8 E4M3:
   123 of 126 expert tensors bit-exact, the rest within 3.2e-7 relative.
3. **Reductions.** The policy's native form is BF16 input with fp32 accumulation. The prefill MoE combine adds its two
   partial sums in BF16 before a BF16 reduction.
4. **Context.** `/config` reports 1,048,576 tokens, but one request can hold at most 956,928 (prompt + output) in the
   KV pool; a longer one gets HTTP 400, which voids the run. 127 corpus requests in 7 of the 393 traces are longer. The
   first of those traces is the 56th in play order, and one hour at concurrency 1 reaches only the first few.
5. **Harness version.** InferenceX runs Ergo on agentx-harness 1.0.15 or later in the 1.0 line; the image has 1.0.13, as
   the GLM tasks do.

## Device work

Measure and profile kernels through `vibesys-cli submit command <commit> --task ergo-agentx-uc-c1 --gpus N -- <argv>`,
never with DGE-notification profiling (it leaks device memory until a driver reset). Start a job's script with
`ulimit -c 0` and give every process that loads a collective a `NEURON_RT_ROOT_COMM_ID`; the evaluator does both itself.
The driver's `fabric_error` flag on neuron0 and neuron3 is stale and harmless. A check needs `--gpus 64`; a measure
takes the whole node. Read `merlin/serving/ergo/docs/KNOWN_DEAD_ENDS.md` first.
