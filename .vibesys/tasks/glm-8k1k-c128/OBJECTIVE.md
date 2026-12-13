# GLM-5.3-Flash on Trainium2, InferenceX 8k1k with MTP: concurrency 128 (service profile C128)

Raise the 8k1k serving throughput of merlin's GLM-5.3-Flash engine (`merlin.serving.glm5_flash`) for
`zai-org/GLM-5.3-Flash` (FP8 checkpoint, revision `46a050b`) on one trn2.48xlarge: 16 Trainium2 chips, 64 LNC2
NeuronCores (the hardware budget; the evaluator audits 64 full-model engines, one on each logical core 0-63).

This is one of six tasks, one per InferenceX concurrency (`glm-8k1k-c1`, `-c8`, `-c16`, `-c32`, `-c64`, `-c128`),
ported from the GLM-5.3-Flash campaign's `glm-8k1k-c<N>-mtp-r1` tasks: same evaluator (g2-mtp1 with the -r1 isolation
rule), same probes, same headline. All six run the shared evaluator `.vibesys/evaluators/glm5-flash/`; this task's
`task.json` is the one place that names what is under test: profile `C128`, concurrency 128. Separate kernels,
layouts and profiles per concurrency are allowed. Results are not comparable across the six tasks, nor with the
campaign's tasks.

**Headline** `tput_per_chip_8k1k` (tok/s/chip, max): total (input + output) tokens/s divided by 16 chips, from one
InferenceX 8k1k client run (`fixed-seq point`, isl 8192, osl 1024, random-range-ratio 0.8, 10C prompts after 2C
warm-up, temperature 0, ignore_eos) against a fresh service at C = `/config.bench_concurrency`, which must be 128.
The headline is 0 unless the median interactivity (1000 / median TPOT ms) is >= 15.0 tok/s/user and, with MTP, the
run's committed / verify_steps is within 2% of the fixed acceptance length (below). Noise floor and minimum gain:
`objectives.toml`.

**MTP, measured the SemiAnalysis way.** Speculative decoding with the checkpoint's own MTP layer is allowed. Speed
runs fix the acceptance length (AL, mean tokens committed per verify step, bonus included) per draft length:
1.86, 2.52, 3.00, 3.35, 3.60, 3.79, 3.93, 3.99 for 1..8 draft tokens. The service reports `mtp_draft_tokens` and
`mtp_al` in `/config`; the measure launches it with `GLM_MTP_ACCEPT=synthetic` (real draft and verify compute every
step, synthetic accept count with the run mean equal to the AL), the check with `GLM_MTP_ACCEPT=real` (exact greedy
acceptance, output equal to plain greedy decoding). Draft 0 (no MTP) is also valid.

**Base:** merlin main at the commit that adds this task (profile `C128` as it is there); its validation jobs
and numbers are in that commit's message.

**Scope:** `merlin/serving/glm5_flash/**` except `merlin/serving/glm5_flash/reference/**` (the FP32 reference model the
oracle records come from). Everything else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**` (the task
directories and the shared evaluator with its oracle records). Layout, buckets, slots and the profile's settings may
change; the service must report the keys the contract lists, `max_context` 9216 and `cores` 64.

**Correct:** `.vibesys/evaluators/glm5-flash/CONTRACT-8k1k.md` holds in full. In short: FP8 checkpoint weights (or
BF16 dequant) with BF16 activations, nothing lower; no skipped work; exact indexer top-512 and sigmoid top-8 routing;
greedy outputs match the FP32-oracle prefixes; chat equals completions through the template; exact `ignore_eos`
counts and EOS stop; invalid requests get 400 / 422; a disconnect frees the request within 10 s; 8 concurrent passkey
retrievals each return their own key or a one-digit slip of it (placement-dependent fp32 reduce-scatter order), never
another request's key. The protected `check` tests all of it with the service it launches.

**Rules:** no serving engine other than `merlin.serving.glm5_flash` executes, and no import from vllm, vllm_neuron,
sglang or tensorrt_llm; no caching or special-casing across benchmark requests or samples; no change to the evaluator,
the oracle records or the task. Never purge the Neuron compile cache (`/opt/neuron-compile-cache` = `/vibesys/cache`).

**Device work:** measure and profile kernels on the device through `vibesys-cli submit command <commit> --image
harness --gpus N -- <argv>` (N NeuronCores, contiguous; `NEURON_RT_VISIBLE_CORES` names them). A full check needs
`--gpus 64`; a measure takes the whole pool alone. Use the smallest N that answers the question, `timeout` every run,
and report isolated and composed device numbers against the retained kernel on the same inputs before claiming a gain.
