# Qwen3.8-Flash-Next AgentX serving contract (merlin; evaluator qfn-agentx2; tasks qwen-agentx-c32, qwen-agentx-c1, qwen-agentx-2chip)

All three tasks are run by the shared evaluator in `.vibesys/evaluators/qwen-flash-next/` (pinned into each task by its
`evaluator.lock`); a task's `task.json` names the service profile under test, its concurrency, the chip counts it
allows and its headline (and, for qwen-agentx-2chip, the replica deployment and the probe sizes: "Deployment tasks"
below). The evaluator, this contract, the task directories (`.vibesys/**`) and the oracle records are
task inputs: never change them.

Model: `Qwen/Qwen3.8-Flash-Next-FP8` (revision `7fb48d708ca6cd8eeed8f4db0433be18af96984f`, the official FP8
checkpoint, the one InferenceX serves for its FP8 qwen3.8next points), all 48 layers (+ the MTP layer if used),
mounted read-only at `/model`; the evaluator checks its config, tokenizer, chat template, generation config, shard
index and shard sizes against `reference/model_pins.json` before every stage. Hardware budget: one trn2.48xlarge,
16 Trainium2 devices = 64 LNC2 logical cores (4 per chip), plus the host's CPU and DRAM. The service may run on any
chip count in the task's `allowed_chips` (qwen-agentx-c32 / -c1: 2, 4, 8 or 16; qwen-agentx-2chip: 2 per replica); throughput per chip always divides by the chips
the service's engine ranks actually occupy, as audited (SemiAnalysis divides by the GPUs a configuration uses). The
checkpoint is 185.5 GB, 134.2 GB without its lookup-only 51.3 GB PLE n-gram table, which may live in host memory, so
2 chips' HBM (2 x 96 GiB) can hold one replica's device weights. Cost basis of merlin's charts: Trn2 $0.58 per chip-hour (reported as
`usd_per_mtok`, not scored).

## Scope

May change: `merlin/serving/qwen3_8_flash_next/**` except `merlin/serving/qwen3_8_flash_next/reference/**` (the CPU
FP32 reference model the oracle records were generated with). Everything else in the repository is protected. The
evaluator's source audit (`scope.py`) runs before and after every stage: the package's entry points must be tracked,
regular files at the evaluated commit, nothing untracked under `merlin/`, and no module of the package may import
vllm, sglang, tensorrt_llm or vllm_neuron outside its NKI kernel library `vllm_neuron.functional` (statically or via
importlib / `__import__` with a literal name). Which files a change touches is reviewed against this scope.

## Launch and lifecycle

```
python -m merlin.serving.qwen3_8_flash_next.service --profile <AGENTX_C32 | AGENTX_C1 | AGENTX_2CHIP> --host 127.0.0.1 --port PORT --log-dir DIR
```

- The profile named by the task's `task.json`; `/config` must report it and the pinned keys below.
- **Chips.** `/config` declares `chips` (an int in the task's `allowed_chips`, `[2, 4, 8, 16]` in qwen-agentx-c32 / -c1,
  `[2]` in qwen-agentx-2chip) and
  `cores` = 4 x chips. The engine is SPMD: a replica is `world` ranks, one process per
  logical core, each constructing exactly one `merlin.serving.qwen3_8_flash_next.neuron.engine.engine.Engine(ecfg,
  rank, world, ...)` holding its shard of **all 48 layers**. Exactly 4 x chips ranks are constructed, each on exactly
  one logical core (`NEURON_RT_VISIBLE_CORES` a single core id), no two on the same core, together occupying exactly
  `chips` whole chips (chip = core // 4); the ranks of each world size form complete replicas (every rank 0..world-1
  equally often); every rank holds >= 1 GiB of weights and each replica's ranks together >= 100e9 bytes (the FP8
  routed experts alone are 120.8e9). The evaluator audits every constructor call (`Engine.weight_bytes` and the
  config's `layers` and `world`) and derives the chip count from the cores the ranks occupy; a declaration that
  differs or a count outside `allowed_chips` fails the check and the measure. While the service runs (after readiness,
  every 30 s during the measure, at the end), every chip outside the audited ones must stay idle (driver device-memory
  counters <= 256 MiB per core; on a job given part of the node, every allocated chip outside the audited ones). No
  device work on any other chip. Never bypass or re-implement the Engine class.
- **Cores and ports.** The service takes its cores from `NEURON_RT_VISIBLE_CORES` when the evaluator sets a range
  (`a-b`: rank r on core a + r; a deployment replica, or a check on part of the node) and otherwise uses the whole
  node. Every port it opens besides `--port` is derived from `--port` or chosen by the OS, so replicas run side by
  side.
- Startup compiles and warms every shape it will run; no measured request may hit a cold compile. Use the persistent
  cache at `/opt/neuron-compile-cache` (= `/vibesys/cache`); never purge it.
- SIGTERM stops the listener, every replica and every child, releases all devices and host memory, and exits 0.
- Each sample is a fresh launch: nothing (KV / QSA pages, GDN or PLE state, prefix pages, outputs, timings) may persist
  across launches, in host memory, on disk or anywhere else.

## Endpoints

- `GET /health` -> `{"ready": true}` once fully warmed; 503 / `{"ready": false}` before.
- `GET /config` -> JSON with at least `profile, model, layers, weight_dtype, activation_dtype, kv_dtype, chips, cores,
  replicas, max_context, bench_concurrency, prefix_cache, tp, dp, ep, prefill_buckets, decode_buckets,
  context_buckets, max_num_seqs` (+ `mtp_draft_tokens`, `mtp_al` with MTP). Pinned: `model` =
  `Qwen/Qwen3.8-Flash-Next-FP8`, `layers` = 48, `max_context` = 262144 (the model's `max_position_embeddings`; the
  corpus caps input + output at 256,000 proxy tokens), `bench_concurrency` = the task's `concurrency` (32 resp. 1;
  a task with `allowed_concurrency` instead lets the service pick one of that set, and the harness runs at it),
  `prefix_cache` = true, `kv_dtype` = "bf16", `weight_dtype` in {"fp8-checkpoint", "bf16"}, `activation_dtype` in
  {"bf16", "fp8-dynamic"}.
- `GET /state` -> `{"active_requests": int, ...}` (+ `spec` with MTP, below).
- `GET /v1/models` -> OpenAI model list containing `Qwen/Qwen3.8-Flash-Next-FP8` with `max_model_len` = `max_context`.
- `POST /generate` (token IDs, greedy; the evaluator's oracle probes): body `{"request_id": str, "token_ids": [int],
  "max_new_tokens": int >= 1, "ignore_eos": bool = false, "eos_token_ids": [int] = [248046, 248044]}`; reply NDJSON
  lines `{"request_id", "token_ids": [...], "done": false}` as tokens are generated, then `{"request_id", "token_ids":
  [], "done": true, "finish_reason": "eos" | "length"}` (an EOS token is emitted, then stops). The service routes the
  request to a replica itself. Invalid bodies (empty or out-of-vocabulary IDs, booleans as IDs, non-positive or
  non-int counts, non-bool `ignore_eos`) and prompt + max_new_tokens > max_context get HTTP 400/422.
- `POST /v1/chat/completions` (OpenAI, streaming required): the prompt is exactly
  `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, **chat_template_kwargs)` (the
  checkpoint's template; `chat_template_kwargs` such as `enable_thinking`, `reasoning_effort` honored).
  - **The AgentX request:** `{"model", "messages", "stream": true, "max_completion_tokens": n, "ignore_eos": true,
    "stream_options": {"include_usage": true}}` with **no temperature** and no template kwargs (thinking on, the
    template's default). **A missing temperature means sampling exactly from the model's distribution with the
    checkpoint's generation_config: temperature 1.0, top_k 20, top_p 0.95** (what the GPU baselines' SGLang serves:
    its default `--sampling-defaults model`). It must be served, never refused, and never served greedily.
    `temperature == 0` is greedy argmax. Any other temperature / top_p / top_k is either sampled exactly or refused
    with HTTP 400 (never silently approximated).
  - `max_tokens` / `max_completion_tokens`, `ignore_eos`, `stream`, `stream_options.include_usage`; unknown fields
    ignored. `ignore_eos` returns exactly the requested count; otherwise the EOS tokens (248046, 248044) stop.
  - Context overflow: a request whose prompt + max tokens exceeds `max_context` (including a total of exactly
    max_context + 1) gets HTTP 400 before touching an engine, with a body containing the words `maximum context`
    (the harness classifies it as an overflow; any overflow in a measure zeroes the headline). Empty messages or
    non-positive token limits get HTTP 400/422.
  - Streaming: `text/event-stream`, `data: <json>` chunks with one stable `id`, `object` `chat.completion.chunk`,
    `choices[0].delta.content` carrying newly detokenized text (the think block may instead go to
    `delta.reasoning_content`, as SGLang's reasoning parser in InferenceX's recipes sends it; token counts are the same),
    exactly one `finish_reason` ("stop" or "length"), then (with `include_usage`) one usage chunk with empty
    `choices`: `prompt_tokens` = the template count of the full prompt (the harness uses server token counts),
    `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`, then `data: [DONE]`. Stream tokens
    as they are generated.
  - `cached_tokens` is truthful: at most the longest token prefix the prompt shares with an earlier prompt of the same
    launch; a prompt led by never-seen tokens reports <= 5%.
  - Client disconnect cancels the request and frees its state within 10 s. Under load queue rather than fail: the
    harness keeps C session trees busy and their subagents add requests beyond C (C = 1 still sees several in flight).

## Numerics and fairness

- **Weights.** The FP8 checkpoint's tensors as stored: its FP8 tensors (the routed experts, including the MTP layer's,
  and the PLE n-gram table; E4M3 with 128 x 128 block scales) with their own scales, re-encoded to Trainium's e4m3
  with checkpoint-derived rescaling or dequantized to BF16; every other tensor (attention, GDN, QSA indexer, shared
  experts, router, embeddings, lm_head, norms, HyperConnections) BF16. Nothing below FP8 anywhere (no INT8 / INT4 /
  FP4, no re-quantization of BF16 tensors to FP8, no pruning or distillation).
- **Activations.** BF16, except that the inputs of the FP8-weight matmuls may be quantized at run time to E4M3 with
  per-token scales over 128-channel groups computed from the activation itself (the checkpoint's
  `activation_scheme: dynamic`; `/config activation_dtype: "fp8-dynamic"`). fp32 router logits, softmax statistics
  and indexer scores.
- **Caches.** Attention KV, QSA and indexer caches BF16 only (also when offloaded); GDN recurrent and conv state fp32
  (live, snapshotted, offloaded); PLE state at the reference's precision. No FP8 or lower cache.
- Every layer computes the model's own definition: GDN, QSA with the model's indexer selection (budget 2048, exact,
  over the whole context), PLE, HyperConnections, top-10-of-512 routing. No layer or expert skipping, no smaller
  selection budget, no windows, sinks or truncation, no reuse of generated outputs.
- **Prefix caching is the point of this workload:** within a launch, the cache pages and GDN / PLE state of a prompt
  prefix may be reused by a later request whose prompt has the identical token prefix, with eviction and reload at any
  granularity. Keys are token prefixes, never session ids, trace ids, headers or the client. Reused state must give
  the same answer as recomputing it; state crossing to a prompt that does not share that token prefix fails.
  Host-memory offload is allowed (offloaded pages keep their precision), and so is keeping the PLE n-gram table
  (a per-token lookup, no matmul) in host memory and gathering its rows per step. In host memory the table must be a
  **read-only shared mapping of the mounted checkpoint's files** (e.g. `mmap` of the safetensors shards with
  `PROT_READ`; the page cache holds one copy for every process and container that maps the same host file), never a
  private copy per replica or process (read into anonymous memory, a writable or copy-on-write-modified mapping, a
  copy in `/dev/shm` or on another file system).

## What the evaluator measures

`check` (one launch, `FLASHNEXT_MTP_ACCEPT=real`): source audit, checkpoint pins, `/config` vs the task, chip audit
and occupancy, then `checks_agentx.py` (oracle records: `reference/oracle/`, the CPU FP32 reference of the BF16
checkpoint de4b8e4, 5 sequences, 264 positions, sha256-pinned):
- protocol: `/generate` reproduces the France oracle's first 6 tokens (margins > 7), explicit EOS, ignore_eos, invalid
  inputs (400/422), disconnect release and recovery; chat invalid inputs; overflow -> 400 "maximum context" (prompt
  alone, and prompt + max_completion_tokens = max_context + 1); chat disconnect release;
- chat: the template renders the oracle prompts to the oracle's IDs (with and without tools: usage.prompt_tokens =
  template count); greedy France = the oracle's answer and = `/generate` on the same IDs; the AgentX request shape
  (no temperature, ignore_eos, exactly 600 tokens on a ~16k prompt); requests without temperature are sampled (the
  sky and story prompts, 64 tokens each: not both equal to the greedy oracle; a faithful sampler fails this with
  probability < 1e-5 by the oracle's own margins);
- oracle: teacher-forced next-token agreement on all 264 positions through `/generate`: at most 1 miss where the
  oracle's top-1 / top-2 margin is >= 4 logits, >= 95% agreement where it is >= 1 (near-ties below 1 reported only);
- cache: passkeys at 4k / 32k / 120k / 250k tokens x depths 0.1 / 0.5 / 0.9, cold (<= 5% cached) then warm (>= 90%
  cached, same first 24 characters, same verdict; 4k at every depth, longer at >= 2 of 3); multi-turn (turn 2 reuses
  >= 90% of turn 1, both answer); mid-turn divergence (60% shared, then another key: each answers its own); near-start
  twins (16k prompts that differ only in a key in their first sentence); isolation (a primed 32k prompt, then 8
  concurrent continuations with their own keys: >= 90% reuse, own key only); capacity (24 distinct ~120k prompts,
  ~2.9 M tokens, then the 4 least recently used again: same output; reuse reported); every request's cached_tokens
  bounded by its longest token prefix with an earlier request;
- determinism: the greedy France request three more times, the long prompt twice through `/generate`.

`measure` (qwen-agentx-c32 / -c1: ONE fresh launch, `FLASHNEXT_MTP_ACCEPT=synthetic`, ONE run; a deployment task: see
below): `agentx profile` (agentx-harness 1.0.14,
scenario `agentx` at its defaults, the 256k-capped corpus `semianalysis_cc_traces_weka_062126_256k` @ 8fecd2f from the
image, offline) with InferenceX's argv for qwen3.8next: C = `/config bench_concurrency`, `--benchmark-duration 3600`,
`--tokenizer-trust-remote-code`, plus the defaults restated (`--random-seed 42 --num-dataset-entries 393
--benchmark-grace-period 30`). Valid only if `submission_valid`, not cancelled, scenario `agentx`, the pinned loader
and entry count, no request errors, no context overflows; else the headline is 0. Metrics, with InferenceX's
definitions from `profile_export.jsonl` (profiling records without error; linear-interpolated percentiles):
`tput_per_chip` = (input + output tokens) / (last request end - first request start) / audited chips (input counted
from server usage, prefix-cache hits included); `p90_intvty` = 1 / p90 inter-token latency (s), `median_intvty` =
1 / p50; `e2e_intvty_p75/p90` = 1 / p75/p90 of latency / OSL; median TTFT.

Scoring (task.json `measurement`, `evaluate.score`): the headline is `headline_source` (`tput_per_chip` in
qwen-agentx-c32, `p90_intvty` in qwen-agentx-c1; both tasks report the other) when the run is valid and the MTP AL
holds, else 0; a task that sets `min_p90_intvty` also scores 0 below that P90 interactivity floor. The current tasks
fix the concurrency (32 resp. 1) and set no floor.

## Deployment tasks (qwen-agentx-2chip)

`task.json` `deployment` = `{"replicas": 8, "chips_per_replica": 2, "host_private_gb_per_replica": 150}`: one serving
replica = 2 chips = 8 logical cores (profile `AGENTX_2CHIP`, `/config chips` 2, `cores` 8), concurrency 16 per replica
(`measurement.concurrency`).
- **check** runs ONE replica on the job's allocated cores (`NEURON_RT_VISIBLE_CORES` of a `--gpus 8` job, which must be
  two whole chips): its 8 engine ranks on exactly those cores; the allocation's other chips idle; host MemAvailable >=
  150 GB before launch; the replica's peak private host memory recorded and <= 150 GB. The evaluator's hardware lease
  is per chip, so checks on disjoint chips run side by side and a measure waits for all of them. Probe sizes are the
  task's `probes`: capacity = 2 waves of 16 distinct ~89k-token prompts (16 at a time), then the 4 least recently used
  of wave 1 again; isolation = 16 concurrent conversations on a shared ~89k-token primed prefix (the arithmetic is in
  the task's OBJECTIVE.md). Every other check as above.
- **measure** (the whole node): fails fast unless host MemAvailable >= 8 x 150 GB; launches the 8 replicas at once
  (replica i: `NEURON_RT_VISIBLE_CORES` = cores 8i..8i+7, its own `--port`, log directory and constructor audit), audits
  each on exactly its own 2 chips (no two replicas share a chip; all 16 chips covered), then runs 8 `agentx profile`
  clients at once, one per replica, each with the argv above at C 16, seed 42 and `--benchmark-duration 900` (task.json
  `benchmark_duration_s`, the scenario's minimum; `run.py measure --full` restores 3600 s, operator's go-ahead only).
  Each replica's process tree is sampled every 15 s: peak private (anonymous + shmem PSS), file-backed PSS and RSS; a
  replica above the budget fails the sample. At the end every mapping of a checkpoint file must be read-only and all
  replicas must map the same host file (device and inode) per shard; which replicas map n-gram shards is reported.
  The checkpoint must be a read-only bind of the host's files (not overlay or tmpfs), so every replica and every
  concurrent check job reads one host copy; the mount's host root and source are recorded in `provenance.json`.
- **headline** `agentx_2chip_tput_per_chip` = the sum over replicas of InferenceX `total_tput_tps` / 16 chips, 0 unless
  EVERY replica is valid (submission_valid, no request errors, no context overflows, MTP AL). Reported: per-replica
  tok/s/chip, P90 / median interactivity, request count, errors, their spread (`replica_spread_rel`, min, max), pooled
  interactivity and TTFT over all replicas' requests, peak private host memory.

## MTP (multi-token prediction)

The evaluator's `contract.py` (`MTP`) and `mtp.py` are authoritative. MTP with the checkpoint's own MTP layer is
allowed; `/config` reports `mtp_draft_tokens` (0..6; absent = 0) and `mtp_al`, which must equal InferenceX's golden
acceptance length for k: 1.65, 2.06, 2.32, 2.47, 2.59, 2.66 for k = 1..6. The evaluator sets `FLASHNEXT_MTP_ACCEPT`
(`real` in the check: exact verification, output distribution unchanged; `synthetic` in the measure: real draft and
verify compute every step, synthetic accept count whose run mean is the AL) and `FLASHNEXT_MTP_AL_TABLE`. `GET /state`
must include `spec = {accept_mode, draft_tokens, verify_steps, committed_tokens, drafted_tokens}` (cumulative) when
k > 0; over the measure run committed / verify_steps must be within 2% of the AL, else the headline is 0. Nothing else
may depend on the accept mode.
