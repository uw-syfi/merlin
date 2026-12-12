# flashnext.service — live HTTP service around the frozen SPMD engine

A persistent service for Qwen3.8-Flash-Next (BF16, all 48 layers + MTP) on one trn2.48xlarge: two data-parallel
replicas of the unchanged `flashnext/neuron/engine` (32 logical cores each). Every returned token comes from that
request's own `Engine.prefill_step` / `Engine.decode_step` on the device. The engine, ops and model sources are
frozen; this package only adds the service around them (contract: `.vibesys/tasks/qwen-flashnext-r1/
CANDIDATE_CONTRACT.md`).

## Launch

```
python -m flashnext.service --profile A --host 127.0.0.1 --port 8000 --log-dir /path/to/logs [--timeline]
```

| flag | meaning |
| --- | --- |
| `--profile A\|B\|X\|AGENTX_2CHIP` | frozen profile (below); required |
| `--host`, `--port` | HTTP listener (bound before the ranks start) |
| `--log-dir DIR` | logs go to `DIR/service/` only |
| `--timeline` | opt-in per-step scheduler/forward rows (seed `serve.py` format) |
| `--gloo-port-base`, `--comm-port-base` | replica k uses gloo port base+k and `NEURON_RT_ROOT_COMM_ID=127.0.0.1:(base+1000k)`; default: an OS-chosen gloo port and root port 20000 + 125 x (replica's first core) (`profiles.comm_port`) |

Cores: `NEURON_RT_VISIBLE_CORES` (a range `a-b` or a list) gives the service its cores; replica k's rank r runs on
the (world k + r)-th of them; unset = cores 0, 1, ... A profile that needs more cores than given exits 10.

Run from the repository root in the task image, as its own process group (the evaluator uses
`start_new_session=True`). Startup loads 2 x 32 engine ranks and warms every reachable shape; with the persistent
Neuron cache this takes tens of minutes (much longer on a cold cache). Progress is in the process output (one line
per rank per warmed shape). Never clear the libtorch/NKI caches. A rank whose start-up makes no progress (phase
change, log line, warm-up region call) for the profile's `warmup_stall_s` (1,800 s) fails the service with the
rank, its phase and the idle time (exit 12/13) instead of waiting out the caller's timeout.

Processes: the supervisor (`supervisor.py`; HTTP frontend + monitor; imports no torch) spawns 64 rank processes
(multiprocessing "spawn", same process group, full environment inherited, no `-I/-E/-S`). Rank r of replica k sets
its replica's `NEURON_RT_ROOT_COMM_ID`, then enters seed `launch._worker`, which applies the seed NRT/thread
environment, pins it to core `32k + r` and joins the replica's gloo world (`rank.py`).

Each rank then (`replica.py`): constructs exactly one `Engine(EngineConfig(**profile.engine_kwargs()))`; warms the
seed's automatic shape grid computed for the largest context (16384): every prefill `T x C` with `C >= T` and every
decode `B x C` (the engine adds the MTP regions); calls `new_request` + `release` once per DP group (loads the
slot-reset region, allocators restored); passes a gloo barrier. Rank 0 then reports ready. A warmup shape that fails
makes the rank exit (code 13), it is never served cold.

## Profiles (frozen; `profiles.py`)

Common: 2 replicas on cores `0-31`, `32-63`; EP32 / moe TP1, `all_gather` MoE dispatch, `block` regions,
`reduce_scatter_all_gather`, 4096 KV blocks and 72 slots per DP group, context buckets [2048, 4096, 8192, 16384],
decode buckets [1, 2, 4, 8, 16], `dp_mode=split`, `load_mtp=True`; scheduler `max_num_seqs=16`, `min_chunk=64`.

| profile | attn DP x TP (= GDN TP) | max_batch_tokens | prefill buckets | MTP draft tokens |
| --- | --- | --- | --- | --- |
| A | 8 x 4 | 512 | 128, 256, 512 | 1 |
| B | 4 x 8 | 1024 | 128, 256, 512, 1024 | 0 |

Profile X (AgentX, `AgentXProfile`): attention DP4 x TP8, MTP off, context buckets [2048, 16384, 65536, 131072,
262144], decode buckets [1, 4, 8], prefill buckets [128, 512, 2048] with 2048 warmed only at C <= 65536
(`big_prefill`), max_batch_tokens 2048, max_num_seqs 8. The QSA cache is stored once per TP group (`kv_shards` 4,
`neuron/ops/qsa.md` "Sharded QSA cache"): 8193 local blocks per rank, 1,048,576 tokens per DP group; 32 state slots
and a 48-entry on-device snapshot bank per DP group; exact on-device sampling of top_k <= 64 (`sample_k`). X warms
exactly the shapes its scheduler can issue (`AgentXProfile.grid`) plus the slot/bank copy regions.

Profile AGENTX_2CHIP (`AgentXFP8Profile`, task qwen-agentx-2chip): the FP8 checkpoint
`Qwen/Qwen3.8-Flash-Next-FP8` at `/model`, ONE replica of 2 chips (8 ranks on the given cores), attention TP8 x DP1
with the sharded QSA cache (KV head h on chip h), MoE EP8 with the FP8 routed experts dequantized in-graph, the PLE
n-gram table read from a read-only mapping of the checkpoint on the host (`neuron/engine/ple_host.py`), fp32 GDN
conv state, no MTP layer, `layer` regions, concurrency 16 (`max_num_seqs` 16, decode buckets [4, 8, 16]),
prefill buckets [512, 1024] with 1024 warmed only at C <= 131072 (max_batch_tokens 1024), context buckets
[16384, 65536, 131072, 262144], 11777 local QSA blocks per rank (1,507,328 tokens), the rest as X. Its `/config` has the AgentX contract's keys (`weight_dtype` fp8-checkpoint, `chips` 2, `cores` 8,
`bench_concurrency` 16, `tp`/`dp`/`ep`, ...). Layout and HBM sizing: the `AgentXFP8Profile` docstring. Device dry
run without the service (synthetic stand-in checkpoint): `python -m
merlin.serving.qwen3_8_flash_next.neuron.engine.dryrun --profile AGENTX_2CHIP --synthetic`.

`EngineConfig` gets exactly the keyword set seed `serve.py:main_rank` passes (layers 0-47, world 32, tp, ep 32,
dp_mode, moe_dispatch, tp_collective, moe_a2a_cf 0, granularity, mtp_k, the three bucket lists, num_slots,
num_blocks); every other field keeps its default. At readiness the supervisor compares each replica's actual
`EngineConfig` with the profile and refuses to serve on any difference (exit 10).

## Endpoints

- `GET /health` -> `{"ready": true}` (200) once both replicas are loaded and warmed; before that
  `{"ready": false}` with 503.
- `GET /config` -> the contract keys only: `profile, model, dtype, layers, replicas, cores, attn_dp, attn_tp,
  gdn_tp, moe_ep, moe_tp, moe_dispatch, granularity, tp_collective, num_blocks, num_slots, context_buckets,
  decode_buckets, prefill_buckets, max_batch_tokens, draft_tokens, decode_before_prefill,
  max_prefill_chunks_per_group`.
- Profile X also serves `POST /v1/chat/completions` (OpenAI chat: `messages`, `tools`, `chat_template_kwargs`,
  `max_completion_tokens`/`max_tokens` (default: the rest of the 262,144-token context), `temperature`/`top_k`/
  `top_p` (defaults from `generation_config.json`; sampling needs 1 <= top_k <= 64, a disabled or larger top-k is
  refused rather than approximated), `seed`, `ignore_eos`, `stream`, `stream_options.include_usage`), `GET
  /v1/models`, `GET /state` (scheduler, placement and prefix-cache statistics) and `GET /metrics` (Prometheus,
  `vllm:prefix_cache_*` and `flashnext:*` families). Prompts are rendered with the checkpoint's own chat template
  (`transformers.AutoTokenizer`, loaded from `FLASHNEXT_MODEL_DIR`) in a thread pool; overflow is a 400 whose message
  contains "maximum context length"; `usage.prompt_tokens_details.cached_tokens` is the restored prefix depth.
  Replica choice: sticky `X-Correlation-ID`, else the replica that saw the deepest block-aligned prefix, else the
  least loaded.
- `POST /generate` with a JSON object:

  | field | type | |
  | --- | --- | --- |
  | `request_id` | nonempty string | required; unique among in-flight requests (else 409) |
  | `token_ids` | nonempty list of ints in [0, 248320) | required |
  | `max_new_tokens` | int >= 1 | required |
  | `replica` | int, 0 or 1 | required |
  | `ignore_eos` | bool | default `false` |
  | `eos_token_ids` | list of ints in [0, 248320) | default `[248046, 248044]` |

  Types are exact (`true` is not an int, `1.0` is not an int, `"true"` is not a bool); unknown fields, malformed or
  non-finite JSON are rejected. A request must fit the compiled contexts: `len(token_ids) + max_new_tokens +
  draft_tokens + 1 <= 16384` (the whole-request KV reservation) and `len(token_ids) + largest prefill bucket - 1 <=
  16384`. Invalid requests get 400/422 before any IPC and never reach an engine; 503 before readiness.

  Response: HTTP 200, `Content-Type: application/x-ndjson`, chunked; only JSON event lines, written as soon as each
  real forward returns: `{"request_id": "...", "token_ids": [..], "done": false}` (1 token per forward, or the
  verify token plus accepted MTP draft with profile A), then exactly one `{"request_id": "...", "token_ids": [],
  "done": true, "finish_reason": "length"|"eos"}`. Output is clipped to `max_new_tokens`; unless `ignore_eos`,
  generation stops after the first id in `eos_token_ids` (included, `finish_reason` `eos`). Closing the connection
  before `done` cancels the request: it is dropped if still waiting, or removed, unreserved and released at the next
  engine step boundary.

## Scheduling (`scheduler.py`, `replica.py`)

Per replica, only rank 0 reads live input. Each step it drains its inbox (never blocking while work exists; when
idle it waits at most 5 ms for a request) and broadcasts the ordered records over the replica's gloo world with
explicit CPU tensors: one 1-element header broadcast per step, plus one payload broadcast when records exist
(`new`: request_id, a per-replica increasing integer `rid`, prompt, max_new, ignore_eos, EOS ids; `cancel`: rid).
All 32 ranks apply the same records in order, then run seed `serve.py`'s logic unchanged: FIFO admission to the
least-loaded eligible DP group (whole-request KV block reservation, >= k+1 free slots, <= 16 running), at most one
chunk of the oldest prefilling request per group, `decode_step` before `prefill_step(items, follow)`, each called
only with work, finished requests removed/unreserved/released at step end (decode emissions first). Rank 0 pushes
each forward's tokens to the frontend with a non-blocking queue put as soon as the forward returns. After readiness
the engine is called only for live requests (no keepalive or probe forwards); the service adds no device sync.
`tests/test_seed_equivalence.py` runs the original seed loop and this scheduler on the same workload and requires
identical engine call sequences.

Profile X runs `agentx_scheduler.py` instead (same record broadcast and step structure): an exact token-ID prefix
trie per DP group (`prefix_cache.py`; lineages of physical blocks, refcounted, owner-only writes) with GDN/PLE
snapshots at S = 32 * floor((P - 4) / 32) and near-end snapshots at S - 2048 / S - 512 when that costs no prefill
step; placement by deepest cached prefix, then sticky affinity, then load; whole-request admission that evicts trie
entries first (KV pressure: LRU leaves; state pressure: four eviction classes); chunk cuts that respect the warmed
grid; per-row sampling uniforms derived from (seed or rid, output index), identical on every rank.
`tests/test_agentx_determinism.py` requires identical engine calls from two schedulers fed the same records.

## Shutdown

SIGTERM (or SIGINT) to the process group: the supervisor stops listening (open streams are not waited for), lets
every rank exit (they die on the group SIGTERM; SIGKILL after 15 s), runs multiprocessing's exit finalizers, stops
and reaps the spawn resource tracker (which ignores SIGTERM), then kills and reaps every remaining descendant —
the supervisor is a child subreaper, so orphaned grandchildren are re-parented to it — and exits with
`os._exit(0)` (no interpreter-teardown joins). The whole sequence is bounded at 50 s; nothing is left in the group.
Ranks also carry `PR_SET_PDEATHSIG=SIGKILL`, so they cannot outlive the supervisor. A rank killed by the group
SIGTERM is a shutdown, not a crash.

## Exit codes

An unexpected rank death stops the service immediately with the code of the phase that rank was in.

| code | phase | meaning |
| --- | --- | --- |
| 0 | ok | clean shutdown after SIGTERM/SIGINT |
| 10 | config | bad CLI/profile/log dir, or a replica's actual EngineConfig differs from the profile |
| 11 | spawn/init | a rank failed to start or died before/during process-group init |
| 12 | construct | a rank died while constructing its Engine (weights, pools) |
| 13 | warmup | a rank died during warmup / slot-reset load / startup barrier, or a warmup shape failed |
| 14 | serving | a rank died after readiness |
| 15 | frontend | the HTTP port could not be bound or the HTTP server failed |
| 16 | internal | unexpected supervisor error |

## Logs (`LOG_DIR/service/`)

- `provenance.json` (always): profile, `/config`, EngineConfig kwargs, scheduler knobs, cores, gloo ports, NRT
  communicator ids, rank pids, each replica's reported actual EngineConfig / warmup time / warmed shapes, Python
  flags, `NEURON_*` environment, sha256 of every file of this package.
- `requests.jsonl` (always): one row per request: receive, admit, first token, finish (leader clock), first/last
  bytes sent, token count, finish reason or `cancelled`, disconnect and cancel-ack times, replica, rid, DP group.
- `timeline_r<k>.jsonl` (`--timeline`): header + one row per engine step in the seed `serve.py` format (kind, decode
  requests and prefill tokens per group, padded shapes, `forwards` with per-forward launch/wait/wall ms, launches,
  running/waiting) plus the record-exchange time.
- `failure.json` (fatal errors) and `shutdown.json` (exit code, every rank's exit status and phase, tracker stop,
  descendant sweep).

Rank and supervisor progress lines go to standard output.

## Tests

```
python3 -m pytest -q flashnext/service/tests
```

CPU only: no test imports `libtorch_neuronx_lite`, `flashnext.neuron.runtime` or the engine module, and none opens
a device. `fake_engine.py` implements the engine API surface the service uses over the engine's real host allocator
(`state.Alloc`), with k=1 forwards that emit 1-2 tokens, prefix restores checked against their snapshots and grid
asserts; `fake_rank.py` / `fake_service.py` (test-only, unreachable from the
CLI) run the real supervisor, frontend, gloo record broadcast and scheduler with it (2 replicas x 4 ranks).

- `test_scheduler.py`: seed rules, EOS/max_new clipping of two-token emissions, cancel while waiting / in prefill /
  in decode, allocator restoration.
- `test_seed_equivalence.py`: identical engine calls to the original `serve.main_rank` loop (profile A and B shapes).
- `test_prefix_cache.py`, `test_near_end.py`, `test_agentx_scheduler.py`, `test_agentx_determinism.py`: the prefix
  trie (sibling lineages, duplicates, eviction classes, refcounts), near-end cut points and exact restores, AgentX
  placement / admission / eviction / sampling / cancellation, replicated determinism and grid compliance.
- `test_service.py`: `/config` equals the evaluator's `COMMON`+`PROFILES` with exact JSON types, the evaluator's 8
  invalid cases (+ more) -> 400/422 with health preserved and no engine call, raw NDJSON/chunked bytes, EOS /
  ignore-EOS, 20 concurrent isolated requests, disconnect -> release on every rank in < 10 s, identical per-rank call
  logs and restored allocators, health gating, group SIGTERM -> exit 0 with an empty group (orphaned SIGTERM-ignoring
  grandchild and resource tracker included), phase exit codes for rank deaths.
- `test_profiles.py`, `test_protocol.py`: profile table, EngineConfig kwargs, warmup grid, validation, records.
- `test_integrity.py`: the 94 frozen files match `reference/seed_hashes.json`, the task directory is unchanged, and
  the service code has no access to evaluator capture files/variables, no unwrapping and no module patching.
