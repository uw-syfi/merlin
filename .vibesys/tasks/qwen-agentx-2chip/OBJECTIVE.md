# Qwen3.8-Flash-Next on Trainium2, SemiAnalysis AgentX — tok/s per chip of 2-chip replicas at concurrency 16

Raise the AgentX serving throughput per chip of merlin's Qwen3.8-Flash-Next engine
(`merlin.serving.qwen3_8_flash_next`) for `Qwen/Qwen3.8-Flash-Next-FP8` (the official FP8 checkpoint, revision
`7fb48d7`, the one InferenceX's FP8 GPU points serve), served as **one replica per 2 Trainium2 chips** (8 LNC2 logical
NeuronCores) at **concurrency 16 per replica**. The measure fills one trn2.48xlarge with **8 independent replicas**
side by side (replica i on cores 8i..8i+7, chips 2i and 2i+1), each with its own AgentX client, all at once; the
headline is their summed throughput over the 16 chips. The checkpoint is 185.5 GB: 134.2 GB without its lookup-only
51.3 GB PLE n-gram table, which lives in host memory (shared, see Rules), so the rest fits in a replica's 2 x 96 GB of
HBM with room for the KV cache.

**Workload.** SemiAnalysis AgentX as InferenceX runs it for qwen3.8next: multi-turn agentic coding traces replayed by
the SemiAnalysis harness (`agentx-harness==1.0.14`, scenario `agentx` at its defaults) on the **256k-capped** corpus
`semianalysisai/cc-traces-weka-062126-256k` (revision `8fecd2f`): 393 traces, 68,266 requests, 6.89 G input tokens;
per-request input median ~88.8k, mean ~101k, p90 ~204k, max 255,808 tokens; output median 376, mean 860; input +
output <= 256,000. Each request re-sends the whole session history (`/v1/chat/completions`, streaming, `ignore_eos`,
**no temperature: sampled with the checkpoint's generation_config, T 1.0 / top_k 20 / top_p 0.95**, thinking on), so
most prompt tokens are a prefix of the session's previous prompt; subagents fan out inside their parent's lane.

**Headline** `agentx_2chip_tput_per_chip` (tok/s/chip, max): the sum over the 8 replicas of InferenceX's
`total_tput_tps` (input + output tokens of each replica's profiled requests over their span; input counts the
server's `usage.prompt_tokens`, so prefix-cache hits count) divided by 16 chips. **Every** replica must come back
`submission_valid` with no request errors and no context overflows (and, with MTP, its committed / verify_steps within
2% of the fixed AL), else the headline is 0. Reported alongside (not scored): each replica's tok/s/chip, P90 and median
interactivity, request count and errors; their spread (`replica_spread_rel` = stdev / mean of the replicas' tok/s/chip,
min and max); P90 / median interactivity, E2E-normalized interactivity p75 / p90 and median TTFT pooled over every
replica's requests; each replica's peak host memory; `usd_per_mtok` at Trn2 $0.58 per chip-hour.

**One sample** (`objectives.toml`: 1 sample; provisional noise floor, and how the replica spread enters it): 8 fresh
replicas, then per replica `agentx profile --concurrency 16 --benchmark-duration 900 --tokenizer-trust-remote-code
--public-dataset semianalysis_cc_traces_weka_062126_256k --random-seed 42 --num-dataset-entries 393
--benchmark-grace-period 30` against it. 900 s is the scenario's own minimum window (valid without an override; the
harness's warm-up comes first: each lane jumps 25-75% into its trace with its full history, then 10 cache-pressure
requests per lane, excluded from metrics). `run.py measure --full` uses SemiAnalysis's exact 3600 s window for a final
confirmation; it runs only on the operator's go-ahead (a command job on the whole node, `--gpus 64`).

**Concurrency** is the task parameter `measurement.concurrency` in `task.json` (16 from the capacity estimate below; 12
is a one-value change). The replica layout (8 x 2 chips) and the per-replica host-memory budget are
`task.json` `deployment`.

## Capacity arithmetic (why C16, and the probe sizes)

- KV per token, BF16: 12 full-attention layers (of 48; `full_attention_interval` 4) x 2 KV heads x 256 dims x K and V
  x 2 bytes = **24,576 B** (+2,048 B for the MTP layer's attention, +768 B for the compressed indexer cache: ~27.4 KB).
  GDN state is per sequence, not per token: 36 layers x 48 heads x 128 x 128 x 4 B = 113 MB (+4 MB conv) per live
  session, ~1.9 GB at C16.
- HBM per replica: 2 x 96 GB = 192 GB. FP8 weights without the n-gram table: 134.2 GB, leaving ~58 GB before runtime
  and activation buffers: about **2.1-2.4 M tokens** of KV.
- C16 at the corpus's typical context: 16 x 89k (per-request median; mean 101k) = **1.42 M tokens = ~35 GB** (~39 GB
  with MTP and indexer; 1.62 M at the mean). Sessions above that (p90 204k) and retained prefixes beyond the live set
  need eviction or host offload.
- Check probes sized from this (`task.json` `probes`): **capacity** = wave 1 of 16 distinct ~89k-token prompts sent 16
  at a time (the C16 working set at once), wave 2 of 16 more (distinct set 2.85 M tokens, ~70 GB, more than the ~58 GB
  left), then the 4 least recently used of wave 1 again, which must answer as they did cold after eviction and reload
  or recompute; every request must succeed (queue, never fail). **Isolation** = 16 concurrent conversations on one
  shared ~89k-token primed prefix, each answering only its own key and reusing >= 90% of the prefix. The 16-chip tasks'
  capacity probe (24 x 120k = 2.88 M tokens, ~71 GB, 16 at once = ~47 GB live) does not fit one 2-chip replica at C16.
  Every other check is as in the contract (passkeys to 250k, oracle agreement, prefix reuse, determinism, overflow).

## Check and measure

- **check** (`run.py check`): correctness of **one** 2-chip replica on the job's 8 allocated cores
  (`NEURON_RT_VISIBLE_CORES`, e.g. `16-23`; submit with **`--gpus 8`**); up to eight checks run on the node at once.
  The replica's 8 engine ranks must sit on exactly those cores (two whole chips); the job's other allocated chips stay
  idle; the per-chip hardware lease serializes only jobs that share a chip. The host must have MemAvailable >= 150 GB
  before launch; the replica's peak private memory is recorded and must stay <= 150 GB.
- **measure** (`run.py measure`, the whole node): MemAvailable >= 8 x 150 GB before launch, else it fails fast; then
  the 8 replicas launch at once, each with `NEURON_RT_VISIBLE_CORES` = its own 8 cores and its own port, log directory
  and constructor audit; each is audited on exactly its own 2 chips; the 8 clients run at once; each replica's peak
  private host memory (anonymous + shmem PSS of its process tree) and file-backed share are recorded every 15 s, and
  a replica above 150 GB private fails the sample.

## Rules (in addition to the contract)

- **Host memory.** Eight replicas share one 2 TB host. The PLE n-gram table may be host-resident **only as a read-only
  shared mapping** of the mounted checkpoint (e.g. an `mmap` of its safetensors shards, `PROT_READ`), which the page
  cache shares across processes and containers: never one private copy per replica (read into anonymous memory, a
  writable or copied mapping, `/dev/shm`). The evaluator checks that the checkpoint is a read-only bind of the host's
  files (the operator mount `qwen-model`, the same host files for every replica and every concurrent check job), that
  every mapping of a checkpoint file is read-only and that all replicas map the same host file (device and inode); it
  reports which replicas map n-gram shards and each replica's private memory, and enforces the 150 GB private budget
  (`task.json` `deployment.host_private_gb_per_replica`).
- **Ports and cores.** The service takes its cores from `NEURON_RT_VISIBLE_CORES` (a range `a-b`; rank r on core
  a + r) and must derive every port it opens besides `--port` from `--port` or let the OS choose (eight replicas run
  side by side), and must not touch cores or chips outside its range.
- Everything else as in `qwen-agentx-c32`: FP8 like the GPU baselines, request semantics, the oracle checks, prefix
  caching within a sample only, no caching across samples, no special-casing of the corpus or harness, host offload
  allowed, MTP per the SemiAnalysis protocol, no other serving engine, no change to the evaluator, its records or the
  task, never purge the compile cache (`/opt/neuron-compile-cache` = `/vibesys/cache`), no measure without the
  operator's go-ahead.

**Base:** merlin main + this task + the relocation of the misplaced service-profile test out of reference/tests (the
commit that moves `test_service_profiles_invariants` from the protected
`merlin/serving/qwen3_8_flash_next/reference/tests/test_ops_weightless_cpu.py` to
`merlin/serving/qwen3_8_flash_next/service/tests/test_profiles.py`, checked per profile against its own world size,
so a candidate may add profiles). Its service cannot pass yet (no OpenAI chat endpoint, `max_context` 16384, the BF16
checkpoint, no 2-chip profile). The 2-chip port (profile `AGENTX_2CHIP`: TP8 across
both chips, sharded QSA, MoE EP8) is the first candidate; the task's device validation (the base check passes, broken
candidates fail, repeated samples set the noise floor) follows it.

**Scope:** `merlin/serving/qwen3_8_flash_next/**` except `merlin/serving/qwen3_8_flash_next/reference/**`. Everything
else is protected: the rest of `merlin/`, `docs/`, `.vibesys/**` (the task directories and the shared evaluator
`.vibesys/evaluators/qwen-flash-next/` with its oracle records and pins). The service reports the keys
`.vibesys/evaluators/qwen-flash-next/CONTRACT-agentx.md` lists, with profile `AGENTX_2CHIP`, `chips` 2, `cores` 8,
`bench_concurrency` 16 and `max_context` 262144.

**Device work:** `vibesys-cli submit command <commit> --image harness --gpus 8 -- <argv>` for one replica (a full check
is `--gpus 8` too); a measure takes the whole pool alone. The checkpoint is mounted at `/model` (operator mount
`qwen-model`). When several experiments share the node, budget host memory: each replica may use up to 150 GB private,
and the n-gram table must stay one shared page-cache copy.
