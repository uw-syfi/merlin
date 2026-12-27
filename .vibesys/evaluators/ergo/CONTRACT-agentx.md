# Ergo AgentX serving contract (tasks ergo-agentx-uc-c1 and ergo-agentx-uc-c32)

What the service must do, and what the evaluator in this directory checks and measures. The task's `OBJECTIVE.md` says
which files may change, the precision rules and the known gaps to SemiAnalysis's rules.

Model: `Amazon-FMR/Ergo` @ `746d7568`, 1.1T total / 55B active, 64 layers. Layer i is global (full causal attention,
NoPE) when (i + 1) % 4 == 0, so 16 layers; the other 48 use a 512-token sliding window with RoPE. Layer 0 is dense,
layers 1-63 are MoE: 256 experts, sigmoid top-8 with the correction bias, x sqrt(8), per-route RMSNorm, plus a shared
expert. Vocabulary 262,144, max_position_embeddings 1,048,576. Exact math: `merlin/serving/ergo/docs/MODEL.md` and the
CPU reference `merlin/serving/ergo/reference`. Hardware: one trn2.48xlarge, 16 Trainium2 chips = 64 logical
NeuronCores.

## Launch and lifecycle

    python -m merlin.serving.ergo.service --profile <C1 | C32> --host 127.0.0.1 --port PORT \
        --log-dir DIR --meta-dir CHECKPOINT

- The evaluator launches the committed service once for a check and once for every benchmark sample, always fresh.
  Loading, compiling and warm-up happen before `/health` is ready (at most 4 h) and are never scored.
- The environment is the job's without any inherited `ERGO_*` setting, profiling switch or `NEURON_RT_ROOT_COMM_ID`;
  the evaluator sets `ERGO_CHECKPOINT` = `ERGO_MODEL_DIR` = `ERGO_META_DIR` (the pinned checkpoint), `ERGO_DSPARK_DIR`
  (the pinned drafter), the accept mode ("Speculative decoding") and a loopback `NEURON_RT_ROOT_COMM_ID`. What is
  measured is the committed profile. Core dumps are off.
- Engines: every logical core 0-63 runs one rank process that constructs exactly one
  `merlin.serving.ergo.neuron.engine.model.ErgoEngine` with `NEURON_RT_VISIBLE_CORES` = that core, none of them over the
  CPU reference ops. Each also constructs one `merlin.serving.ergo.dspark.drafter.Drafter` (or a subclass) with
  `window` 32768. A `sitecustomize` on PYTHONPATH audits every constructor call.
- Weights: only the files of `reference/weights_pin.json` (weights.py), verified before each launch; a model file
  outside them that any service process opens fails the stage.
- Host memory: the service is killed, and the stage fails, when the node's available memory stays below 64 GiB
  (hostwatch.py). A host KV tier must fit beside the loader.
- SIGTERM stops every process, releases every device and exits 0 within 180 s.
- The profile's shapes are compiled at start-up. Never purge the Neuron compile cache.

## Endpoints

- `GET /health` -> `{"ready": true}` once warmed, else 503.
- `GET /config` -> `profile` (a name, or an object with `name`), `model`, `kv_dtype` (`"bfloat16"`, or
  `{"local": "bfloat16", "global": "bfloat16" | "fp8_e4m3"}`), `max_context` >= 1048576, `chips` 16, `cores` 64,
  `bench_concurrency` (1 or 32) and `layout`. FP8 global KV is accepted in profile C32 only.
- `GET /state` -> `{"active_requests": int, "spec": {...}, ...}`, `spec` as in "Speculative decoding".
- `GET /v1/models` lists `Amazon-FMR/Ergo`.
- `POST /v1/completions` and `POST /v1/chat/completions`, streaming:
  - completions take a string (control tokens such as `<ctrl2>` matched as special tokens, no BOS) or a list of token
    ids; `text` is the plain decode, control tokens rendered as `<ctrlN>`;
  - chat renders the model's `chat_template.jinja` with `messages`, `tools`, `add_generation_prompt=True` and
    `chat_template_kwargs`. The output starts in the reasoning block unless the prompt ends with `<ctrl2>`:
    `delta.reasoning_content` until `<ctrl2>`, then `delta.content`; each `<ctrl3>{"name":..,"arguments":..}<ctrl4>`
    is one `delta.tool_calls` entry;
  - the AgentX request has no temperature and is served greedy; a temperature other than 0 is sampled exactly or
    refused;
  - `ignore_eos` returns exactly the requested count; otherwise `<eos>` (1) and `<ctrl100>` (248) stop generation;
  - `return_token_ids` (completions): every chunk carries the ids of its output tokens; the request is otherwise served
    as without it;
  - `cache_salt`: prefixes are shared only between requests with the same salt;
  - prompt + max tokens above `max_context` -> HTTP 400 whose body says `maximum context`; malformed input -> 400 / 422;
  - usage: `prompt_tokens` (the full template count), `completion_tokens`, `prompt_tokens_details.cached_tokens`;
  - a dropped client frees its request within 10 s; under load requests queue, they do not fail.

## Numerics

- Every layer computes the model's own definition over the whole context: no window, sink, truncation or sampling on
  the global layers, exactly 512 tokens on the local ones, the full top-8 routing, the full vocabulary head.
- Allowed: other accumulation orders, tiled sums, approximate exp / softmax statistics, BF16 rounding at other points
  than the reference, rounding that depends on placement or chunking. The gates below judge them.
- Prefix caching: KV may be reused for a later prompt with the identical token prefix and salt, with eviction, reload
  and host offload at the stored precision. Keys are token prefixes, never session ids, `[rid:]` markers or headers.
- No state crosses between prompts that do not share a prefix. This includes padding: a chunk's padding rows may hold an
  earlier request's leftovers, and nothing may read them. Zeroing buffers on `/admin/reset` or at start-up is no fix:
  the check never resets the service.
- Deterministic: the same request on the same server state gives the same output.

## Speculative decoding

The service speculates with the pinned drafter, at any draft length from 1 to 8, adaptive or not. Drafts come only from
that drafter and the request's own tokens, never from other requests or a cache keyed on prompts. The evaluator chooses
how drafts are accepted when it launches the service:

- `ERGO_DSPARK_ACCEPT=real` (the check): a draft token is committed only if it equals the target's own greedy argmax at
  that position. No relaxed, typical, top-k or confidence acceptance. The step commits the accepted drafts and the
  target's next token.
- `ERGO_DSPARK_ACCEPT=synthetic` (the measure): the drafter and the verify forward run as in the check, with the same
  shapes, for every step. Only the accept decision is replaced: a step commits its first `a` drafts and the target's
  token after them, and `a` is chosen so that the mean tokens per step meets `ERGO_DSPARK_AL_TABLE`
  (`{"1": 1.84, "2": 2.5, "3": 3.01, "4": 3.37, "5": 3.65, "6": 3.88, "7": 4.03, "8": 4.06}`) for each number of
  drafted tokens on its own. A block with fewer drafts than usual counts under the number it really drafted.
- Only `merlin/serving/ergo/dspark/accept.py` may read these two settings (checked in the source). Nothing else may
  behave differently between the modes: not the scheduler, the choice of draft length, the cache or the kernels.
- `/state` `spec` = `{accept_mode, verify_steps, drafted_tokens, accepted_tokens, committed_tokens, by_draft_tokens}`,
  cumulative since launch, at most 3 s old; `by_draft_tokens` = `{"<n>": {verify_steps, accepted_tokens,
  committed_tokens}}`. A verify step is one request's block in one model step, `n` its drafted tokens,
  `committed_tokens` what the request received from it.

The evaluator reads the counters before and after (acceptance.py):

- check: the mode is `real`, verify steps ran, and the counters agree with each other. The real length is reported.
- measure: the mode is `synthetic`; for every draft length, 1 + accepted / verify steps is within 2% of the table; the
  committed tokens match the accepted ones. Otherwise the run scores 0. The achieved length, the golden length of the
  mix and each draft length's share of the verify steps are reported.

## Precision checks (precision.py, weights.py, evaluate.py)

Before a check or a measure launches the service:

- every sum between ranks goes through `Coll.ar` or `Coll.rs` (`neuron/engine/neuron_ops.py`), and both raise on an
  operand that is not fp32, whatever the group;
- `neuron/ops/moe_device.py` `ep_layer_weights` accepts a 6-bit (E4M1) copy of the experts only when nothing in it was
  rounded. A pre-packed copy with a rounded count above 0 raises; a tensor E4M1 cannot hold, packed at load, raises or
  stays in FP8. An exact copy is accepted. Nothing is probed when the engine has no E4M1 form.

On the running service: the drafter's window, and the weight files. Every model file a process opens must be pinned, and so
must every `shards.json`, which decides where the experts come from. The two pinned layouts hold the native MXFP4 value
of every expert weight. `shards-v1-c1`, `shards-v1-c32` and `shards-v1-c32-e4m1` round some of them and are not pinned.
Three expert tensors of `fp8-row-kn` itself are rounded too (layers 5, 61 and 62), so a layout derived during the launch
takes its experts from a pinned layout.

## What the check runs (checks.py, in this order)

Numerics are judged against golden records of the CPU fp32 reference: 5 short chat records (690 greedy steps) and 4
long ones (16k needle, 16k marker copy, 64k needle, 200k needle; 39 steps). Each step has a judged margin (the smaller
of the greedy and the teacher-forced pass's top-1 minus top-2): tier A >= 5.0, no flip allowed; tier B 1.5-5.0, at
most 8 + 1% of them; tier C below 1.5 or passes that disagree, reported only. The reference's own BF16 runs flip 2-6
tier-B steps.

- `oracle`, `harness_shape`, `chat_equivalence`, `invalid`, `disconnect`, `salt`: the protocol above.
- `agentx`: long records cold, then reused; `[rid:]` twins; a 64k session with a follow-up and a mid-turn divergence;
  2 x 16 concurrent 24k pass keys; the session again after that pressure; determinism.
- `tf`: teacher-forced top-1 at every golden step. `fr`: free-running decode with restarts, all records at once.
- `answers`: a 400k needle, its follow-up turn (TTFT <= 0.5 x cold), a 900k needle and a 900k pass key.
- `padded` (padded.py): prompts whose last prefill chunk is padded, cold, over buffers full of other requests'
  leftovers. First a fill of `leftover_fill_tokens` wraps the KV pools. Then 39 cuts of the golden records and 12
  prompts of exact lengths (0, 1, 2, 64, 127, 128, 129, 511, 513, 896, 1000 and 1023 tokens past a 1024 chunk) are
  asked one at a time, each right after a longer prompt that states another code for the same vault, and then again
  mixed in full batches of `padded_batch`. Golden cuts use the tiers above, per phase; the others must answer their
  own code.

What it does not see: an effect that moves only near-ties (margin below 1.5) is reported (`padded_summary.json`
`differ_alone_vs_batch`), not failed. The long golden records are short and confident, so tier-B evidence comes mostly
from the short ones; beyond 200k only answers are checked. A re-quantization of weights after loading is caught only
through its effect on these gates: beyond the precision checks below, the rules in `OBJECTIVE.md` are reviewed on the
diff.

## What the measure runs (agentx_bench.py)

`agentx profile` (agentx-harness 1.0.15) with contract.py's `MEASUREMENT` at the task's concurrency.

- TPOT per request = (latency - TTFT) / (OSL - 1). P90 interactivity = 1000 / p90 TPOT ms over every profiled request.
- **Subagent requests count exactly like main-agent requests**, as SemiAnalysis counts them. Sources: InferenceX's
  aggregation (`inferencex-e2e/infx/results/agentic/artifacts.py` and `request_metrics.py` at `dc3e0018`) keeps every
  successful profiling record, drops only warm-up, failed, cancelled and overflow records, and never reads the agent's
  depth; the harness's metrics do not read it either. The evaluator repeats that aggregation on the per-record export
  and voids the run if its P90 is more than 1% from the harness's. The P90 of the main agent alone and the number of
  subagent requests are reported, for diagnosis only.
- Throughput per chip = total (input + output) tokens/s / 16; input counts `usage.prompt_tokens`, cache hits included.
- Sessions are played in corpus order: concurrency C starts traces 1 to C, each at a seeded point, and a finished lane
  takes the next trace from its start. A faster engine gets further, so two runs share only the workload's
  start.
- Both objectives are 0 unless the run is `submission_valid`, has no request errors and no context overflows, and its
  acceptance is proved ("Speculative decoding").
- One error is tolerated: the harness's "No responses with actual content" on a request whose max_tokens is <= 2, at
  most max(2, 0.5% of the profiled requests). Ergo always reasons, so a 1-2 token reply can be only control tokens
  (`<ctrl2>`, `<ctrl3>`), which stream no text. 222 of the corpus's 98,827 requests are that short. Each error is tied
  to its request through the per-record export and the pinned corpus; anything else voids the run.
