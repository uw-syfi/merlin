# Qwen3.8-Flash-Next on Trainium2, SemiAnalysis AgentX: one 16-chip deployment at C144, tok/s/chip vs tok/s/user

Make merlin's Qwen3.8-Flash-Next engine (`merlin.serving.qwen3_8_flash_next`) serve SemiAnalysis AgentX for
`Qwen/Qwen3.8-Flash-Next-FP8` (the official FP8 checkpoint, revision `7fb48d7`) as **one deployment on all 16
Trainium2 chips of a trn2.48xlarge** (64 LNC2 logical NeuronCores) at **concurrency 144**, with the most system
throughput per chip and the most per-user interactivity. The deployment's layout is the candidate's choice: today's
eight 2-chip colocated replicas behind one frontend (the base), or disaggregated prefill / decode pools (the target is
8:8: two 4-chip prefill pools and one 8-chip decode pool, built in a later phase), or anything else that fills the 16
chips. The evaluator audits what was built, not what was intended (Deployment contract, below).

This task succeeds `qwen-agentx-2chip` (8 independent 2-chip replicas, one client each at C16: 5,128.81 tok/s/chip at
j147, p50 interactivity 10.7 tok/s/user). Here one client drives the whole node, so the deployment, not the harness,
decides which chip serves which session.

**Workload.** SemiAnalysis AgentX as InferenceX runs it for qwen3.8next: multi-turn agentic coding traces replayed by
the SemiAnalysis harness (`agentx-harness==1.0.14`, scenario `agentx` at its defaults) on the **256k-capped** corpus
`semianalysisai/cc-traces-weka-062126-256k` (revision `8fecd2f`): 393 traces, per-request input median ~88.8k tokens,
mean ~101k, p90 ~204k, max 255,808; output median 376, mean 860. Each request re-sends the whole session history
(`/v1/chat/completions`, streaming, `ignore_eos`, sampled with the checkpoint's generation_config, thinking on), so
most prompt tokens are a prefix of the session's previous prompt. Every trace's content is distinct from its first
block (the corpus's per-trace hash scope), so sessions share nothing beyond the chat template; a session's own turns
share everything. The harness sends `X-Correlation-ID` per session.

**One sample** (`objectives.toml`: 1 sample, about 1.5-2 h on the whole node): one fresh launch of the deployment,
then ONE client, `agentx profile --concurrency 144 --benchmark-duration 3600 --tokenizer-trust-remote-code
--public-dataset semianalysis_cc_traces_weka_062126_256k --random-seed 42 --num-dataset-entries 393
--benchmark-grace-period 30`, against its one endpoint. 3600 s is SemiAnalysis's own window; the harness's warm-up
comes first (each lane jumps 25-75% into its trace with its full history, then 10 cache-pressure requests per lane,
excluded from the metrics).

## Objectives (a Pareto pair)

| name | unit | direction | what |
| --- | --- | --- | --- |
| `agentx_pd16_tput_per_chip` | tok/s/chip | max | InferenceX `total_tput_tps` (input + output tokens of the profiled requests over their span; input counts the server's `usage.prompt_tokens`, so prefix-cache hits count) / the **audited** chip count (16) |
| `agentx_pd16_median_intvty` | tok/s/user | max | InferenceX `median_intvty` = 1 / p50 inter-token latency over the profiled requests |

Both are 0 unless the run is valid: `submission_valid`, no request errors, no context overflows, and with MTP the
committed / verify_steps within 2% of the golden AL. Reported every sample (not scored): `p90_intvty` (1 / p90 ITL),
E2E interactivity p75 / p90, median and p90 TTFT, request count, the deployment's peak private host memory, the pool
layout, `usd_per_mtok` at Trn2 $0.58 per chip-hour, the MTP draft length, and `meets_m1`.

**Why a Pareto pair and not one number.** The operator's goal is the cost frontier against Hopper / Blackwell at a
usable interactivity: tok/s/chip is the cost axis (tok/$ = tok/s/chip x 3600 / $0.58), tok/s/user is what InferenceX
plots it against. At a fixed concurrency the two still trade: more sequences per decode step raises throughput and
lowers per-user speed, and P/D moves work between the axes (prefill off the decode chips raises interactivity, fewer
decode chips lowers it). A single tok/s/chip objective with an interactivity gate would hide every gain in user speed
above the gate and give a cliff at it; a single interactivity objective would reward idling chips. With the pair,
`compare` calls a change `better` only when it gains on one axis and loses on neither; a gain on one with a loss on
the other is a `tradeoff`, which goes to the frontier (`vibesys-cli frontier add`), not to the result branch. The p90
interactivity is reported, not scored: it is noisier than p50 (the tail of 144 sessions with 89k-255k contexts), and
Milestone 1 names it as a floor, not a direction.

**Milestone 1** (the operator's, 2026-12-12): >= 25,500 tok/s/chip at >= 35 tok/s/user p50 and >= 30 p90.
`meets_m1` is 1 on a valid run that reaches all three, else 0; it is a report, not an objective and not a gate (the
base is far below it on both axes; the P/D simulator puts the 8:8 layout's better end at about 25.4k tok/s/chip and
46 / 43 tok/s/user at C144).

**Why a fixed C = 144.** The workload is identical for every candidate only if the concurrency is: a candidate-chosen
C in 96-192 would let a candidate buy throughput with interactivity by changing the load rather than the system, and
two candidates at different C could not be compared on either axis. 144 is the middle of the operator's 96-192 band;
it fills 8 x 2-chip replicas at 18 sessions each (the base runs at `max_num_seqs` 16 per replica, so two sessions per
replica queue: valid, slower) and is where the 8:8 simulation's better end sits (C144: 25.4k tok/s/chip, p50 46.1 /
p90 42.8). The trade-off: at C168 the same layout simulates to 28.7k tok/s/chip at p50 44.7 / p90 36.2, more
throughput at a p90 near the M1 floor; switching is the one value `measurement.concurrency` in `task.json`, a new task
version, and the base is measured again. A candidate cannot pick its own C (`/config bench_concurrency` must be 144).

**Noise floors.** `relative_noise` 0.03 for both objectives (`[pareto]`), `min_gain` 0.02 on the throughput
(merlin's retain margin), set before the base was measured from qwen-agentx-2chip's provisional 0.04 at a 900 s
window per 2-chip replica, scaled to a 4x longer window over 144 sessions. The proving measure's two base samples are
the evidence for them.

## Deployment contract (the entrypoint every candidate implements)

The evaluator starts the deployment **once** per check and per sample, from the checkout's root:

```
python -m merlin.serving.qwen3_8_flash_next.service --profile AGENTX_PD16 --host 127.0.0.1 --port PORT --log-dir DIR
```

with `NEURON_RT_VISIBLE_CORES=0-63` (the whole node), `PYTHONPATH` = the evaluator's instrumentation + the checkout,
`QWEN_CONSTRUCTOR_AUDIT` (the constructor audit's file), and `FLASHNEXT_MTP_ACCEPT` / `FLASHNEXT_MTP_AL_TABLE`
(`real` in the check, `synthetic` in the measure). It must:

1. **One process tree, one session.** Every process it starts (frontend, supervisors, every engine rank of every
   pool, KV-transfer helpers) stays in the session the evaluator started (no `setsid`, no daemonizing, no process
   outside the tree): the host-memory watch and the shutdown count that session. SIGTERM to the process group stops
   every pool and child, releases all devices and host memory, and the leader exits 0 within 120 s.
2. **One endpoint.** All of the deployment's HTTP surface (CONTRACT-agentx.md "Endpoints": `/v1/chat/completions`,
   `/generate`, `/v1/models`, `/health`, `/config`, `/state`) is served at `--port`; the routing of a request to
   a pool and instance, and any prefill-to-decode handoff (KV / QSA pages, GDN and conv state, PLE rows, the first
   token), happen behind it. Every other port is derived from `--port` or chosen by the OS. Readiness (`/health`
   `ready: true`) within 14,400 s, every shape compiled and warmed before it.
3. **Engine ranks.** Every rank of every pool is one process on one logical core (its own `NEURON_RT_VISIBLE_CORES`
   a single core id) constructing exactly one
   `merlin.serving.qwen3_8_flash_next.neuron.engine.engine.Engine(ecfg, rank, world, ...)` with all 48 layers, >= 1 GiB
   of weights per rank, and >= 100e9 weight bytes per engine group (instance). Prefill and decode ranks alike: the
   audit sees every constructor call. Exactly 64 ranks on the 64 cores, no core shared, no chip idle.
4. **`/config`** reports the shared contract's keys (CONTRACT-agentx.md) with `profile` `AGENTX_PD16`, `chips` 16,
   `cores` 64, `bench_concurrency` 144, `max_context` 262144, `kv_dtype` `bf16`, `prefix_cache` true,
   `mtp_draft_tokens` 0 or 2 (with `mtp_al` 2.06 for 2), and the deployment's **`pools`**:

   ```
   "pools": [{"name": "prefill0", "role": "prefill",   "chips": [0, 1, 2, 3],      "world": 16, "instances": 1, ...},
             {"name": "prefill1", "role": "prefill",   "chips": [4, 5, 6, 7],      "world": 16, "instances": 1, ...},
             {"name": "decode",   "role": "decode",    "chips": [8, ..., 15],      "world": 32, "instances": 1, ...}]
   ```

   `role` is `colocated` (prefill and decode in the same engine group), `prefill` or `decode`; `chips` are the pool's
   whole chips (chip = core // 4); `world` the ranks per engine group; `instances` the engine groups of the pool; any
   other keys (`tp`, `dp`, `ep`, `max_num_seqs`, buckets, KV capacity, ...) are free-form and recorded. The base
   declares eight `colocated` pools of 2 chips, world 8, one instance each (or one pool of 16 chips with 8 instances).
5. **chips_used** is never taken from `/config`: the evaluator derives it from the cores the constructed engine ranks
   occupy (`chip_audit.json`), requires `/config chips` to equal it and to be 16, and divides the throughput by it.

The evaluator then audits the pools (`evaluator/pd16_pools.py`): names unique; every pool's chips distinct, in 0-15
and in no other pool; the pools together cover exactly the 16 audited chips; 4 x a pool's chips = instances x world;
the ranks on a pool's chips are exactly instances x world ranks of that `world`, forming `instances` complete groups
(ranks 0..world-1 each `instances` times) holding >= instances x 100e9 weight bytes; prefill pools only with a decode
pool and vice versa. The audited layout is written to `pools.json` and reported with every sample. Any mismatch fails
the check and the measure.

## Check and measure

- **check** (`run.py check`, submit with **`--gpus 64`**; a measure runs it first on the whole node): MemAvailable >=
  1,400 GB before launch; one launch with `FLASHNEXT_MTP_ACCEPT=real`; the shared admission (`/config` keys, MTP keys,
  `/v1/models`, the chip audit on all 64 cores, idle-chip occupancy), the MTP draft length (0 or 2) and the pool
  audit; then every probe group of the shared checks (`checks_agentx.py`: protocol, chat, oracle agreement, passkeys
  to 250k at three depths with cache-hit agreement, multi-turn, divergence, twins, isolation, capacity, determinism)
  against the one endpoint, with the host-memory watch (the deployment's private memory <= 1,400 GB, checkpoint
  mappings read-only and one host file per shard). Probe sizes for C144 (`task.json` `probes`): **capacity** = wave 1
  of 144 distinct ~89k-token prompts sent 144 at a time (12.8 M tokens, ~350 GB of KV), wave 2 of 144 more (25.6 M
  distinct tokens, more than either layout holds on device: ~12 M for 8 x 2-chip replicas, ~22 M for an 8-chip decode
  pool), then the 8 least recently used of wave 1 again, which must answer as they did cold after eviction and reload
  or recompute; every request must succeed (queue, never fail). **Isolation** = 16 concurrent conversations on one
  shared ~89k-token primed prefix, each answering only its own key and reusing >= 90% of the prefix: a deployment must
  route a shared-prefix class to where the prefix is (or move the prefix), and a prefix computed in a prefill pool
  counts as reused when the decode side does not recompute it.
- **measure** (`run.py measure`, the whole node): the same gate, launch (`FLASHNEXT_MTP_ACCEPT=synthetic`), admission
  and pool audit; then the one client for the 3600 s window with the occupancy watch (every 30 s) and the host-memory
  watch (every 15 s); both objectives from the run (`evaluator/pd16_evaluate.py` `score`), 0 unless valid.
- **static** (`run.py static`, CPU only): the contract, the shared self-checks, the pool audit on four valid and 17
  broken layouts, the MTP rule, the scoring, and end to end against a CPU mock of the P/D and the colocated layouts
  (`evaluator/pd16_mock.py`), including six broken deployments that must fail admission.

## Rules (in addition to the contract)

- **Hardware budget:** 16 Trainium2 chips, the whole trn2.48xlarge, every chip used (an idle or unaudited chip fails).
- **Host memory.** One deployment on a 2.1 TB host: its private memory (anonymous + shmem PSS of the process tree)
  must stay <= **1,400 GB** (qwen-agentx-2chip's 8 x 150 GB = 1,200 GB plus room for a decode pool's host KV tier; the
  base peaked at ~8 x 130 GB in j147), checked as MemAvailable before launch and as the peak while it runs. The PLE
  n-gram table may be host-resident only as a read-only shared mapping of the mounted checkpoint, one page-cache copy
  for every process (CONTRACT-agentx.md); the evaluator checks the checkpoint mount, every mapping's permissions and
  that every process maps the same host file.
- **MTP:** off, or k = 2 drafts with InferenceX's golden AL 2.06 (synthetic acceptance in the measure, exact
  verification in the check), per CONTRACT-agentx.md; any other k fails admission.
- **Routing:** prefix reuse is keyed by token prefixes, never by session ids, headers or the client; a router may
  use `X-Correlation-ID` as a placement hint (stickiness), never as a cache key. KV / state handed from a prefill pool
  to a decode pool keeps its precision (BF16 KV, fp32 GDN state).
- Everything else as in `qwen-agentx-2chip` and the contract: FP8 like the GPU baselines, request semantics, the
  oracle checks, prefix caching within a sample only, no caching across samples, no special-casing of the corpus or
  harness, host offload allowed, no other serving engine, no change to the evaluator, its records or the task, never
  purge the compile cache (`/opt/neuron-compile-cache` = `/vibesys/cache`), no NTFF / DGE-notification profiles (they
  leak device memory; `system_profile` only), no measure without the operator's go-ahead.

**Base:** merlin's `feat/qwen-agentx-pd16-base`: the qwen-agentx-2chip code (a6eeffb, j147's 5,128.81 tok/s/chip at
8 x C16) plus a profile `AGENTX_PD16` = `AGENTX_2CHIP`'s engine as **8 colocated 2-chip replicas in one service**
(TP8 x EP8 per replica, FP8, `max_num_seqs` 16, MTP off), one frontend routing by sticky `X-Correlation-ID`, then
prefix hint, then least-loaded, `bench_concurrency` 144 and the `pools` declaration. Its interactivity is far below
M1 (no MTP, prefill and decode share every chip); it is the floor the P/D runtime must beat.

**Scope:** `merlin/serving/qwen3_8_flash_next/**` except `merlin/serving/qwen3_8_flash_next/reference/**`. Everything
else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**` (this task directory, its evaluator modules, and the
shared evaluator `.vibesys/evaluators/qwen-flash-next/` pinned by `evaluator.lock`).

**Device work:** a check is `vibesys-cli submit check <commit> --gpus 64`; any other load (a sanity run, a profile,
a tuning sweep) is `vibesys-cli submit command <commit> --image harness --gpus N -- <argv>` with the fewest cores it
needs (a single pool can be brought up on its own chips); a measure takes the whole node alone. The checkpoint is
mounted at `/model` (operator mount `qwen-model`).
