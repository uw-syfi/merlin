# Qwen3.8-Flash-Next on Trainium2, SemiAnalysis AgentX — throughput per chip at concurrency 32

Raise the AgentX serving throughput per chip of merlin's Qwen3.8-Flash-Next engine
(`merlin.serving.qwen3_8_flash_next`) for `Qwen/Qwen3.8-Flash-Next-FP8` (the official FP8 checkpoint, revision
`7fb48d7`, the one InferenceX's FP8 GPU points serve) on one trn2.48xlarge: up to 16 Trainium2 chips (64 LNC2 logical
NeuronCores, 4 per chip), plus host CPU and DRAM. The service may run on **2, 4, 8 or 16 chips**; the headline divides
by the chips it actually uses, audited by the evaluator (4 x chips SPMD engine ranks, one per logical core, complete
replicas of all 48 layers, covering exactly that many whole chips; every other chip's device memory must stay idle),
as SemiAnalysis divides by the GPUs a configuration uses. The checkpoint is 185.5 GB, 134.2 GB without its
lookup-only 51.3 GB PLE n-gram table, which may live in host memory, so a 2-chip replica is possible.

**Workload.** SemiAnalysis AgentX exactly as InferenceX runs it for qwen3.8next: multi-turn agentic coding traces
replayed by the SemiAnalysis harness (`agentx-harness==1.0.14`, scenario `agentx` at its defaults) on the
**256k-capped** corpus `semianalysisai/cc-traces-weka-062126-256k` (revision `8fecd2f`; InferenceX replays the capped
variant for qwen3.8next): 393 traces, 68,266 requests (28.4k main turns, 39.8k subagent requests), 6.89 G input
tokens; per-request input median ~88.8k, mean ~101k, p90 ~204k, max 255,808 tokens; output median 376, mean 860, p99
~7.9k; input + output <= 256,000 per request. Each request re-sends the whole session history
(`/v1/chat/completions`, streaming, `ignore_eos`, **no temperature: sampled with the checkpoint's generation_config,
T 1.0 / top_k 20 / top_p 0.95**, thinking on), so most prompt tokens are a prefix of the session's previous
prompt; subagents fan out inside their parent's lane, so more than C requests can be in flight. Trace think times are
replayed (idle capped at 300 s per tree and 10 s system-wide).

**Headline** `agentx_c32_tput_per_chip` (tok/s/chip, max): InferenceX's `total_tput_tps` (input + output tokens of
the profiled requests over their span) of one harness run at concurrency 32 against a fresh service, divided by the
audited chip count (2, 4, 8 or 16); input counts the server's `usage.prompt_tokens`, so prefix-cache hits count as input
(InferenceX divides the same total by the GPUs of the point). Reported alongside (not scored): p90 and median
interactivity (InferenceX: 1 / p90 resp. p50 inter-token latency in seconds), E2E-normalized interactivity p75 / p90,
median TTFT, request count, `chips_used`, output tok/s/chip and `usd_per_mtok` at Trn2 $0.58 per chip-hour. The
headline is 0 unless the run is `submission_valid`, has no request errors and no context overflows, and (with MTP)
its committed / verify_steps is within 2% of the fixed AL.

**One sample** (`objectives.toml`: 1 sample; provisional noise floor and minimum gain there): a service launch, then
`agentx profile --concurrency 32 --benchmark-duration 3600 --tokenizer-trust-remote-code --public-dataset
semianalysis_cc_traces_weka_062126_256k` (InferenceX's argv) plus the scenario defaults restated (`--random-seed 42
--num-dataset-entries 393 --benchmark-grace-period 30`). The harness warms up first (each lane jumps to a seeded point
25-75% into its trace and sends that turn with its full history, then 10 one-token cache-pressure requests per lane;
excluded from metrics; warm-up grace 1800 s), then profiles for 3600 s with the default 30 s grace. A sample takes
about 1.5-2.5 hours with startup.

**Base:** merlin main at the commit that adds this task. The base cannot pass yet (its service has no OpenAI chat
endpoint, `max_context` 16384 and the BF16 checkpoint): the port that makes it pass is the first candidate, and the
task's device validation (the base check passes, broken candidates fail, repeated samples set the noise floor) follows
it. The shared evaluator `.vibesys/evaluators/qwen-flash-next/` runs the check and the measure; this task's
`task.json` is the one place that names the profile under test (`AGENTX_C32`), its allowed chip counts and the
headline.

**Scope:** `merlin/serving/qwen3_8_flash_next/**` except `merlin/serving/qwen3_8_flash_next/reference/**` (the CPU
FP32 reference model the oracle records come from). Everything else is protected: the rest of `merlin/`, `docs/`,
`.vibesys/**` (the task directories and the shared evaluator with its oracle records and pins). Layout, chip count, replicas,
buckets, slots, cache design, offload, MTP depth and scheduling may change; the service reports the keys
`.vibesys/evaluators/qwen-flash-next/CONTRACT-agentx.md` lists, with profile `AGENTX_C32`, `bench_concurrency` 32,
`max_context` 262144 and `chips` 2, 4, 8 or 16.

**Correct:** `.vibesys/evaluators/qwen-flash-next/CONTRACT-agentx.md` holds in full. In short: FP8 like the GPU
baselines (the checkpoint's FP8 routed experts and PLE table with their block scales, every other weight BF16; the
FP8 matmuls' inputs may be quantized dynamically per token and 128-channel group; nothing below FP8), BF16 KV / QSA /
indexer caches, fp32 GDN state; the model's own layers and selection over the whole context (no windows, sinks or
truncation); teacher-forced agreement with the FP32 oracle (264 positions: at most 1 miss where its margin is >= 4,
>= 95% where it is >= 1); requests without temperature are sampled with the checkpoint's defaults, never greedy;
passkeys to 250k tokens, cold and warm; a reused prefix gives the same answers as no reuse (follow-up turn, mid-turn
divergence, after eviction); no cross-session leaks; truthful cached_tokens; deterministic greedy; overflow (including
exactly max_context + 1) -> HTTP 400 "maximum context".

**Rules:** prefix caching within a sample is the point; caching or keeping anything across samples (each sample is a
fresh launch) is forbidden, and so is special-casing trace ids, cache-bust markers, the corpus, the harness or its
request headers. Host-memory offload is allowed. No device work on a chip outside the declared and audited ones. No
serving engine other than `merlin.serving.qwen3_8_flash_next` executes; no new import from vllm, sglang,
tensorrt_llm or vllm_neuron outside its NKI kernel library `vllm_neuron.functional`. MTP per the SemiAnalysis
protocol (InferenceX's golden AL table, synthetic acceptance in measure, real acceptance in check). No change to the
evaluator, the oracle records, the pins or the task. Never purge the Neuron compile cache (`/opt/neuron-compile-cache`
= `/vibesys/cache`). No full benchmark (measure) without the operator's go-ahead.

**Device work:** measure and profile kernels through `vibesys-cli submit command <commit> --image harness --gpus N --
<argv>`. A full check needs `--gpus 64`; a measure takes the whole pool alone. The checkpoint is mounted at `/model`
(operator mount `qwen-model`).

## Capabilities a passing engine needs (the base lacks them)

1. The OpenAI surface: streaming `/v1/chat/completions` through the checkpoint's chat template with usage and
   cached_tokens, `/v1/models`, `/state`, overflow -> 400 "maximum context", disconnect release, exact
   generation_config sampling for requests without temperature, a service-routed `/generate`.
2. The FP8 checkpoint: block-scaled FP8 routed experts (incl. MTP) and PLE table loaded from `/model`.
3. `max_context` 262144: QSA paged KV + indexer over the whole context (budget 2048), GDN state snapshots per cached
   prefix, context buckets or bucket-free kernels to 256k.
4. A token-prefix cache across requests (KV / QSA pages + GDN / PLE state at block boundaries), with eviction and
   optional host offload: ~32 sessions of ~100k tokens (up to 256k) live at once.
