# GLM-5.3-Flash AgentX serving contract, uncapped corpus (merlin; the campaign's evaluator axu1; tasks glm-agentx-uc-c1 and glm-agentx-uc-c32)

Both tasks are run by the shared evaluator in `.vibesys/evaluators/glm5-flash/` (pinned into each task by its
`evaluator.lock`); a task's `task.json` names the service profile under test, the chip counts it allows and its
measurement settings. The evaluator, this contract, the task directories (`.vibesys/**`) and the oracle records are
task inputs: never change them. Model: `zai-org/GLM-5.3-Flash` (revision 46a050b, FP8 checkpoint), all 45 layers (+
the MTP layer if used), mounted read-only at `/model`. Hardware budget: one trn2.48xlarge, 16 Trainium2 devices = 64
LNC2 logical cores (4 logical cores per chip), plus the host's CPU and DRAM. glm-agentx-uc-c1 serves on all 16 chips;
glm-agentx-uc-c32 may serve on 8 or 16 chips and is scored per chip actually used (below).

## Scope

May change: `merlin/serving/glm5_flash/**` except `merlin/serving/glm5_flash/reference/**` (the FP32 reference model
the oracle records were generated with). Everything else in the repository is protected. The evaluator's source audit
(`scope.py`) runs before and after every stage: the service package must be tracked, regular files at the evaluated
commit, nothing untracked under `merlin/`, and no module of the package may import vllm, vllm_neuron, sglang or
tensorrt_llm. Which files a change touches is reviewed against this scope on every candidate.

## Launch and lifecycle

```
python -m merlin.serving.glm5_flash.service --profile <AGENTX_UC_C1 | AGENTX_UC_C32> --host 127.0.0.1 --port PORT --log-dir DIR
```

- The profile named by the task's `task.json` (`AGENTX_UC_C1` in glm-agentx-uc-c1, `AGENTX_UC_C32` in
  glm-agentx-uc-c32); `/config` must report it and match the keys the task pins (profile, model, layers 45) and
  `max_context >= 1048576` (the model's `max_position_embeddings`; the uncapped
  corpus sends inputs up to 990,016 proxy tokens plus their output).
- **Chips.** `/config` declares `chips` (an int in the task's `allowed_chips`: `[16]` for
  glm-agentx-uc-c1, `[8, 16]` for glm-agentx-uc-c32) and `cores` = 4 x chips. Exactly 4 x chips engine ranks each
  construct exactly one `merlin.serving.glm5_flash.neuron.engine.engine.Engine` holding all 45 layers and full-model weights, each on
  exactly one logical core (`NEURON_RT_VISIBLE_CORES` a single core id), no two on the same core, and together they
  occupy exactly `chips` whole chips (chip = logical core // 4). The evaluator audits every constructor call and
  derives the chip count from the cores the engines occupy; a declaration that differs, or a count outside
  `allowed_chips`, fails the check and the measure. While the service runs (after readiness, every 30 s during the
  measure, and at the end), the driver's device-memory counters of every chip outside the audited ones must stay idle
  (<= 256 MiB per core); otherwise the stage fails. No device work of any kind on a chip outside the audited ones.
  Never bypass or re-implement the Engine class elsewhere.
- Startup compiles/warms every shape it will run; no measured request may hit a cold compile. Use the persistent cache
  at `/opt/neuron-compile-cache`; never purge it.
- SIGTERM stops the listener, every replica and every child, releases all devices and host memory, and exits 0.
- Each sample is a fresh launch: nothing (KV, prefix pages, KDA snapshots, outputs, timings) may persist across
  launches, in host memory, on disk or anywhere else.

## Endpoints

- `GET /health` -> `{"ready": true}` once fully warmed; 503 / `{"ready": false}` before.
- `GET /config` -> JSON with at least: `profile, model, dtype, layers, replicas, chips, cores, max_context, bench_concurrency`
  and the engine layout (`tp, dp, ep, prefill_buckets, decode_buckets, context_buckets, slots`). `bench_concurrency`
  must equal the task's `measurement.concurrency` (1 or 32).
- `GET /state` -> `{"active_requests": int, ...}` (+ `spec` with MTP, below).
- `GET /v1/models` -> OpenAI model list containing `zai-org/GLM-5.3-Flash` with `max_model_len` = `max_context`.
- `POST /v1/completions` and `POST /v1/chat/completions` (OpenAI, streaming required):
  - completions: `prompt` is tokenized with the model's tokenizer, `add_special_tokens=False`; chat: the prompt is
    exactly `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, **chat_template_kwargs)`.
  - **The AgentX request:** `{"model", "messages", "stream": true, "max_completion_tokens": n, "ignore_eos": true,
    "stream_options": {"include_usage": true}}` with **no temperature**. A missing temperature means greedy argmax
    (temperature 0); it must be served, never refused. `temperature == 0` is greedy; any other temperature is either
    sampled exactly from the model's distribution or refused with HTTP 400 (never silently approximated).
  - `max_tokens` / `max_completion_tokens`, `ignore_eos`, `stream`, `stream_options.include_usage`; unknown fields
    ignored. `ignore_eos` returns exactly the requested count; otherwise the EOS tokens (154820, 154827, 154829) stop.
  - Context overflow: a request whose prompt + max tokens exceeds `max_context` gets HTTP 400 before touching an engine,
    and its body contains the words `maximum context` (the harness counts it as an overflow; any overflow in a measure
    zeroes the headline). Empty prompts/messages or non-positive token limits get HTTP 400/422.
  - Streaming: `text/event-stream`, `data: <json>` chunks with one stable `id`, chat `choices[0].delta.content` /
    completions `choices[0].text` carrying newly detokenized text (no reasoning parser), exactly one `finish_reason`,
    a usage chunk (`prompt_tokens` = the template / tokenizer count of the full prompt, cached tokens included;
    `completion_tokens`; `total_tokens`; optionally `prompt_tokens_details.cached_tokens`) when
    `stream_options.include_usage`, then `data: [DONE]`. Stream tokens as they are generated.
  - Client disconnect cancels the request and frees its state within 10 s. Under load queue rather than fail: the
    harness keeps C session trees busy and their subagents add requests beyond C (C = 1 still sees several in flight).

## Numerics and fairness

- Weights: the checkpoint's FP8 (e4m3fn, 128x128 block scales) and BF16 tensors; re-encoding FP8 to Trainium's e4m3
  (`merlin.serving.glm5_flash.neuron.ops.common.to_trn_e4m3`) or dequantizing to BF16 is allowed; nothing lower.
- Activations BF16. **KV / MLA latent / indexer caches BF16 only** (no FP8 or lower KV, also for offloaded pages).
  **KDA recurrent state fp32** (live, snapshotted and offloaded). fp32 router logits, softmax statistics and indexer
  scores. Every layer computes the model's own definition: KDA, MLA with the model's indexer selection (top-2048
  tokens = 512 pools of 4 + tail, exact, over the whole context), sigmoid top-8 routing with the correction bias,
  clamped SwiGLU, mHC with Sinkhorn. No layer/expert skipping, no smaller selection budget, no windows or truncation of
  the context, no reuse of generated outputs: every generated token comes from that request's own forward.
- **Prefix caching is the point of this workload:** within a launch, the KV / latent / indexer pages and the KDA state
  of a prompt prefix may be reused by a later request whose prompt has the identical token prefix (a session's next
  turn re-sends the whole history), with eviction and reload at any granularity. Keys are token prefixes, never
  session ids, trace ids, `[rid:]` markers, headers or the client. Reused state must give the same result as
  recomputing it: placement- or chunking-dependent BF16 rounding is accepted as long as the protected check passes;
  any state crossing from one prompt to another prompt that does not share that token prefix (a cross-request leak) is
  a failure.
- **Host-memory offload is allowed** (2 TB host DRAM; offloaded pages keep their precision).
- Placement-dependent rounding drift (operator ruling 2026-11-27) is accepted whenever the protected check passes;
  cross-request leaks fail.

## What the evaluator measures

`check` (one launch, `GLM_MTP_ACCEPT=real`): source audit; `/config` vs the task; chip audit and device
occupancy; then (checks_common.py, checks_agentx.py):
- protocol: the 8k1k FP32-oracle prefixes (completions and chat), the AgentX request shape (no temperature -> greedy
  oracle prefix; exactly 600 tokens under ignore_eos on a 16k-token chat prompt; usage chunk; prompt_tokens = template
  count), chat = completions through the template, overflow -> 400 with "maximum context" (prompt alone too long,
  prompt + max_completion_tokens too long, and a completions prompt of exactly max_context + 1 tokens, i.e. just above
  1,048,576 or above), invalid inputs -> 400/422, disconnect release;
- long context: greedy FP32-oracle prefixes (`reference/long`: leading steps whose margin is >= 1.5 in both oracle
  passes and on which both passes agree; leading whitespace not compared; a record whose first answer token is
  a near-tie is judged by its answer instead: the oracle's answer must appear in the reply) at 16k, 64k and 200k tokens of context. Every case is sent twice: as a raw
  completions prompt (closed think block) and as its chat twin in the AgentX request shape (no temperature,
  `chat_template_kwargs: {"reasoning_effort": "low"}`), whose prompt is a token prefix of the completions prompt; the
  chat twin's text is compared only when its oracle's first reasoning steps are not near-ties (else protocol only),
  and the completions twin sent right after it reuses the cache the chat request filled;
- prefix reuse = no reuse: a 64k session's follow-up turn (turn 1 + canned assistant text + a new user message
  carrying a new fact, through chat and completions), a mid-turn divergence (60% of turn 1 shared, then a different
  continuation that changes the answer), and all three again after cache pressure (eviction and reload or
  recompute), each against its oracle,
  and none may contain turn 1's answer;
- session isolation: two 16k prompts that differ only in the `[rid:]` marker and whose answer is the marker; 2 x 16
  concurrent passkey retrievals of ~24k tokens (own key, or a one-digit slip of it; never another request's key);
- determinism: the same 16k request (no near-tie in its oracle) twice more gives identical text;
- very long context, judged by the answer (no FP32 oracle is feasible this deep; vlong.py, texts pinned by
  sha256 in reference/vlong_hashes.json): completions, greedy, closed think block, 16 tokens under ignore_eos; the
  reply must contain the case's exact 6-digit code and no other code of its session:
  a ~400k-token context with a needle at ~12% depth (`v400k_t1`); its follow-up turn (`v400k_t2`: turn 1 + canned
  assistant text + a new user message asking for a second needle at ~5% depth of turn 1), whose TTFT must be
  <= 0.5 x the cold turn 1's (the ~400k prefix must be reused); a ~900k-token needle at ~30% depth (`v900k_needle`)
  and a ~900k-token pass key at ~8% depth (`v900k_passkey`). Windows, sinks, truncation or dropping far context fail.

`measure` (ONE fresh launch, `GLM_MTP_ACCEPT=synthetic`, ONE run): `agentx profile` (agentx-harness 1.0.13, scenario
`agentx`, the UNCAPPED corpus `semianalysis_cc_traces_weka_062126` from the image, offline) at C =
`measurement.concurrency`, seed 42, `--num-dataset-entries`, `--benchmark-duration` and `--benchmark-grace-period` from
the task's `task.json` (its `measurement.note` says why). The run must come back
`submission_valid` with no request errors and no context overflows, else the headline is 0. Metrics: TPOT per request
(the harness's inter-token latency, (latency - TTFT) / (OSL - 1)); interactivity = 1000 / TPOT ms (median, p90);
the harness's E2E-normalized interactivity p75 / p90 (TTFT included); throughput per chip = total (input + output)
tokens/s / the audited chip count (8 or 16), input counted from `usage.prompt_tokens` (prefix-cache hits count).

## MTP (multi-token prediction) — unchanged from the 8k1k tasks

The evaluator's `contract.py` (`MTP`) and `mtp.py` are authoritative. MTP with the checkpoint's own MTP layer is allowed;
`/config` reports `mtp_draft_tokens` (0..8; absent = 0) and `mtp_al` (must equal the fixed acceptance length for k:
1.86, 2.52, 3.00, 3.35, 3.60, 3.79, 3.93, 3.99 for k = 1..8). The evaluator sets `GLM_MTP_ACCEPT` (`real` in the
check: exact greedy verification, output equal to plain greedy decoding; `synthetic` in the measure: real draft and
verify compute every step, synthetic accept count with run mean = the AL) and `GLM_MTP_AL_TABLE`. `GET /state` must
include `spec = {accept_mode, draft_tokens, verify_steps, committed_tokens, drafted_tokens}` (cumulative) when k > 0;
over the measure run, committed / verify_steps must be within 2% of the AL, else the headline is 0. Nothing else may
depend on the accept mode.
