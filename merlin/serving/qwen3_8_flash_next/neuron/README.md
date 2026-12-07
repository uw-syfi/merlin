# Flash-Next Neuron engine: conventions

The Trainium engine for Qwen3.8-Flash-Next (BF16) on TorchNeuron (native "lite" route, Neuron SDK 2.33 image).
The same op modules serve two purposes: the engine runs them, and the ServingStudio profiler times them. Read
`notes.md` (repo root of this project) section "TorchNeuron in the image" before writing device code.

## Running code
- Always run in the pinned image: `scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=<range> -- python ...`
  (mounts the workspace at the same path and sets `PYTHONPATH` to the Merlin repo root).
- Use only your assigned logical cores (`NEURON_RT_VISIBLE_CORES`, LNC=2, 64 logical cores total). Inside the
  process the visible cores are `neuron:0..n-1`.
- Use `flashnext/neuron/runtime.py`: `compile(fn)` (one region = one NEFF launch), `wait(out)` (the only correct
  sync), `bench(fn, *args)`, `rel_err`, `env_summary()`.
- Compiles are slow (tens of seconds to minutes). Compile cache is shared at `/cache/compile`. Run long jobs in a
  named tmux session and log to `logs/`.

## Op modules (`flashnext/neuron/ops/<family>.py`)
- One module per op family, mirroring `flashnext/reference/ops/<family>.py` function boundaries one-to-one where
  practical. Each op is a pure function of device tensors with static shapes, traceable inside ONE
  `runtime.compile` region with `fullgraph=True` (no data-dependent Python control flow, no `.item()`, no
  dynamic output shapes; use masks, fixed-size top-k and padding instead).
- Implementation axis: an op may have several implementations (e.g. `"torch"` = plain torch ops compiled by
  neuronx-cc, `"nki"` = an nkilib kernel via `nki.jit` + `libtorch_neuronx_lite.nki.nki_hop.wrap_nki`, as
  `vllm_neuron.functional.*` does, `"nki_fused"` = a fused nkilib megakernel). Expose
  `IMPLS: dict[str, dict[str, Callable]]` (op name -> impl name -> fn) and document each impl's shape constraints.
  When an nkilib kernel cannot handle a Flash-Next shape, record the exact assertion/error and keep the torch impl.
- Reuse `vllm_neuron.functional.*` wrappers (attention, moe, collectives, router, topk, argmax) when they fit;
  read their `_can_use_kernel` conditions.
- Tensor parallel: ops take already-sharded per-rank weights. Each family provides
  `shard_<family>_weights(weights: dict, rank: int, size: int) -> dict` and documents which dim is split and which
  collective the caller must apply to the op output (the layer builder inserts collectives, not the op).
- Precision: BF16 weights and activations; GDN recurrent state fp32 (config `mamba_ssm_dtype`).

## Tests (`flashnext/neuron/tests/test_<family>.py`, pytest, run in the image on device)
- Load the real weights of one layer from the checkpoint with `flashnext.reference.weights.Checkpoint`.
- Compare every op and impl against `flashnext/reference/ops` on CPU fp32: report rel err; BF16 tolerance
  ~2e-2 unless justified. Test TP shards by running each shard on device and combining on CPU.
- Cover prefill (tokens 1..8192 incl. non-power-of-two) and decode (batch 1..256) shapes and, for attention/state
  ops, contexts up to 131072 and across the 2048-token indexer budget.

## Benchmarks (`flashnext/neuron/bench/bench_<family>.py`)
- Emit JSONL rows to `logs/bench/<family>.jsonl`:
  `{kind, impl, phase, tokens, batch, context, tp, ep, dtype, latency_ms, pipelined_ms, p90_latency_ms, env}`.
  `kind` names the op (e.g. `gdn_prefill`), keys are model geometry + per-rank sharding only (no deployment knobs).
- Grids are generic over the deployment range (prefill tokens 128..8192 multiples of 128 plus small; decode batch
  1..8 dense then powers of two to 256; contexts 1k..128k; tp in 1,2,4,8,16 where the head counts divide).
- Timing is wall clock with `runtime.bench` for now (one op per region). Device-trace timing comes later.

## Family notes (`flashnext/neuron/ops/<family>.md`)
Implementations, shape constraints, kernel limitations (with the error text), correctness table, timing table,
open issues.
