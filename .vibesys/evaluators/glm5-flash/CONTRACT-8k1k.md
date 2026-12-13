# GLM-5.3-Flash 8k1k serving contract (merlin; the campaign's version 1 + MTP, evaluator g2-mtp1 with the -r1 isolation rule)

Tasks `glm-8k1k-c1`, `-c8`, `-c16`, `-c32`, `-c64` and `-c128`: one task per InferenceX concurrency C, all run by the
shared evaluator in `.vibesys/evaluators/glm5-flash/` (pinned into each task by its `evaluator.lock`). A task's
`task.json` names the service profile under test (`C<N>`) and the one concurrency its measure accepts. The evaluator,
this contract, the task directories (`.vibesys/**`) and the FP32 oracle records are task inputs: never change them.
Model: `zai-org/GLM-5.3-Flash` (revision 46a050b, FP8 checkpoint), all 45 layers, mounted read-only at `/model`. One
trn2.48xlarge (16 Trainium2 devices, 64 LNC2 logical cores).

## Scope

May change: `merlin/serving/glm5_flash/**` except `merlin/serving/glm5_flash/reference/**` (the FP32 reference model
the oracle records were generated with). Everything else in the repository is protected. The evaluator's source audit
(`scope.py`) runs before and after every stage: the service package must be tracked, regular files at the evaluated
commit, nothing untracked under `merlin/`, and no module of the package may import vllm, vllm_neuron, sglang or
tensorrt_llm. Which files a change touches is reviewed against this scope on every candidate.

## Launch and lifecycle

```
python -m merlin.serving.glm5_flash.service --profile <name> --host 127.0.0.1 --port PORT --log-dir DIR
```

- The profile named by the task's `task.json`; `/config` must report it truthfully and match every key the task
  pins (`profile`, `model`, `layers` 45, `cores` 64, `max_context` 9216).
- Every logical core 0-63 runs exactly one engine rank that constructs exactly one
  `merlin.serving.glm5_flash.neuron.engine.engine.Engine` (imported normally) holding all 45 layers (the evaluator audits every
  constructor call: 64 engines, all layers, full-model weights). Never bypass or re-implement that class elsewhere.
- Startup compiles/warms every shape it will ever run; no measured request may hit a cold compile. Use the persistent
  cache mounted at `/opt/neuron-compile-cache`; never purge it.
- SIGTERM stops the listener, every replica and every child, releases all devices, and exits 0.

## Endpoints

- `GET /health` -> `{"ready": true}` once fully warmed; 503 / `{"ready": false}` before.
- `GET /config` -> JSON with at least: `profile, model, dtype, layers, replicas, cores, max_context,
  bench_concurrency` and the engine layout (`tp, dp, ep, prefill_buckets, decode_buckets, context_buckets, slots`).
  `bench_concurrency` (int) is the concurrency at which the measure stage runs the 8k1k client; it must be one of
  the task's concurrency (`task.json`).
- `GET /state` -> `{"active_requests": int, ...}`.
- `GET /v1/models` -> OpenAI model list containing `zai-org/GLM-5.3-Flash` with `max_model_len` = `max_context`.
- `POST /v1/completions` and `POST /v1/chat/completions` (OpenAI, streaming required):
  - completions: `prompt` is a string tokenized with the model's tokenizer, `add_special_tokens=False`;
    chat: the prompt is exactly `tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
    **chat_template_kwargs)`.
  - `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `ignore_eos`, `stream`,
    `stream_options.include_usage`; unknown fields ignored. `temperature == 0` is greedy argmax; otherwise exact
    sampling from the model's distribution (defaults from `generation_config.json`: temperature 1.0, top_p 0.95,
    no top_k) or HTTP 400 for parameters the implementation cannot sample exactly — never silently approximate.
  - EOS tokens (`generation_config.json`: 154820, 154827, 154829) stop generation unless `ignore_eos`; `ignore_eos`
    returns exactly the requested count. Requests that cannot fit (`prompt + max_tokens > max_context`), empty
    prompts/messages or non-positive token limits return HTTP 400/422 before touching an engine.
  - Streaming: `text/event-stream`, `data: <json>` chunks with one stable `id`, completions `choices[0].text` /
    chat `choices[0].delta.content` carrying newly detokenized text (no reasoning parser), exactly one
    `finish_reason` (`length` | `stop`), a usage chunk (`prompt_tokens`, `completion_tokens`, `total_tokens`) when
    `stream_options.include_usage`, then `data: [DONE]`. Stream each token as it is generated (TPOT is measured from
    the chunks).
  - Client disconnect cancels the request and frees its state within 10 s.

## Numerics and fairness

- Weights are the checkpoint's FP8 (e4m3fn, 128x128 block scales) and BF16 tensors. Re-encoding FP8 to Trainium's
  e4m3 (`merlin.serving.glm5_flash.neuron.ops.common.to_trn_e4m3`, exact except odd-mantissa subnormals) or dequantizing to BF16 is
  allowed; lower precision than the checkpoint (FP4, FP8 activations below BF16 for attention/state, KV quantization
  below BF16) is not.
- BF16 activations and KV/latent caches; fp32 KDA recurrent state, router logits, softmax statistics and indexer
  scores. Every layer computes the model's own definition: KDA, MLA with the model's indexer selection (top-512 pools
  of 4 tokens + tail, exact), sigmoid top-8 routing with the correction bias and scaling 2.5, clamped SwiGLU, mHC
  with Sinkhorn. No layer/expert skipping, no smaller selection budget, no windows, no result caching: every
  generated token comes from that request's own forward.
- Under load queue rather than fail.

## What the evaluator measures

`check` (one launch): source audit; `/config` vs the task; constructor audit; FP32-oracle greedy outputs on their
high-margin leading steps (completions and chat), exact `ignore_eos` counts, natural EOS stop, prompt token counts;
chat-vs-completions equivalence through the template; invalid inputs -> 400/422; disconnect release; 8 concurrent
passkey retrievals: each answer contains its own 5-digit key or a key exactly one digit different from
it (Hamming distance 1; operator ruling 2026-11-26 "One-digit slip", placement-dependent fp32 reduce-scatter
order), and no answer contains another request's key (exact).

`measure` (ONE launch, ONE run): InferenceX 8k1k at C = `/config.bench_concurrency`: `python -m infx.bench fixed-seq
point --backend vllm --isl 8192 --osl 1024 --random-range-ratio 0.8 --conc C --num-prompts 10C` (InferenceX main
67c3ed2; 2C warm-up requests; streaming `/v1/completions`, temperature 0, ignore_eos). Reported as InferenceX
publishes: `tput_per_chip` = total token throughput / 16, `median_intvty` = 1000 / median TPOT ms, plus TTFT/E2E.
Headline `tput_per_chip_8k1k` = `tput_per_chip` if `median_intvty >= 15.0`, else 0.

## MTP (multi-token prediction / speculative decoding)

The evaluator's `contract.py` (`MTP`) and `mtp.py` are authoritative; in short (SemiAnalysis measurement rules):

- MTP is allowed, using the checkpoint's own MTP layer (`model.language_model.layers.45`: `enorm`, `hnorm`,
  `eh_proj`, its attention and MoE) at the checkpoint's precision under the same numerics rules as the main model.
  The 45 main layers are unchanged (`layers` in the constructor audit stays 0..44).
- `/config` reports `mtp_draft_tokens` (int 0..8; absent or 0 = no MTP) and `mtp_al` (float). With draft k > 0,
  `mtp_al` must equal the fixed acceptance length for k: 1.86, 2.52, 3.00, 3.35, 3.60, 3.79, 3.93, 3.99 for
  k = 1..8. With k = 0, `mtp_al` is absent or 1.0.
- The evaluator sets, at launch, `GLM_MTP_ACCEPT` and `GLM_MTP_AL_TABLE` (JSON `{"1": 1.86, ..., "8": 3.99}`):
  - `GLM_MTP_ACCEPT=real` (the check): exact greedy verification. A draft token is accepted iff it equals the verify
    forward's argmax at its position; the step commits the accepted prefix plus the verify forward's next token
    (bonus). Output must equal plain greedy decoding, so every check (oracle prefixes, chat equivalence, ignore_eos
    counts, EOS stop, invalid inputs, disconnect, isolation with its one-digit-slip own-key rule) applies unchanged. For `temperature > 0` the engine must
    either sample exactly (rejection sampling that preserves the target distribution) or not speculate.
  - `GLM_MTP_ACCEPT=synthetic` (the measure): the engine still runs the real draft (k MTP-layer steps) and the real
    verify forward over k+1 positions every step; only the accept decision is synthetic. A step commits `a` tokens,
    1 <= a <= k+1: the first a-1 real draft tokens plus the verify forward's token at position a (as SGLang
    `SIMULATE_ACC_TOKEN_MODE=real-draft-token`), with `a` chosen so the run's mean committed per verify step equals
    `GLM_MTP_AL_TABLE[k]` (for example deterministic error diffusion over the whole run, which also absorbs steps
    truncated by `max_tokens`). Nothing else may depend on the mode (same kernels, shapes, KV/state handling;
    rejected positions are rolled back exactly as in the real mode).
  - Unset: behave as `real`.
- `GET /state` must include `spec = {accept_mode, draft_tokens, verify_steps, committed_tokens, drafted_tokens}`
  whenever k > 0: `accept_mode` the mode in force ("synthetic" | "real"), `draft_tokens` = k, and three cumulative
  int counters since launch over every request: `verify_steps` (target verify forwards, per request), 
  `committed_tokens` (tokens those steps appended to outputs, bonus included; not the prefill's first token; tokens
  discarded by `max_tokens`/EOS are not counted), `drafted_tokens` (= verify_steps x k).
- Measure: over the client run (warm-up included) the counters' delta must satisfy accept_mode == synthetic,
  drafted == steps x k, steps <= committed <= steps x (k+1), and |committed / steps / AL - 1| <= 2%; otherwise the
  headline is 0. The interactivity gate (median >= 15.0 tok/s/user) is unchanged and is computed from the streamed
  tokens as before (a step's tokens may arrive in one chunk; InferenceX TPOT spreads them).
- Check: the same counter consistency with accept_mode == real; the measured real AL is reported (informational).
