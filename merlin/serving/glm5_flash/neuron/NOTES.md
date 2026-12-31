# Device facts inherited from the Qwen3.8-Flash-Next Trainium2 campaign (seed records/notes.md, verbatim)

Paths refer to the Qwen repository. Same image and runtime here: use `scripts/nrun.sh`, cache /scratch/neuron-cache.
Do not call `.float()` on a device tensor; use `.cpu().float()`.

## TorchNeuron in the image (native "lite" route) — measured 2026-10-24
- No `torch_neuronx` package. The runtime is `libtorch_neuronx_lite` (vllm-neuron 0.29's native route). Device
  `neuron:N` (PrivateUse1); `torch.neuron` exposes only current_device/is_available/synchronize.
- Compile backend: `libtorch_neuronx_lite.compile.native_backend.register()` -> `"neuron_native_lite"`
  (vllm-neuron uses the same; "neuron" is reserved for full torch_neuronx). Eager mode also works (slow: 1024^3 bf16
  matmul 1.3 ms/call).
- Every NEFF loads collectives: set `NEURON_RT_ROOT_COMM_ID` (nrun.sh sets 127.0.0.1:63182) or nrt_load fails NRT_INVALID.
- `torch.neuron.synchronize()` does NOT wait for lite Executor executions; read back one output element instead.
- Runtime queue is small: set `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256` or many back-to-back launches fail
  "Execution Queue Full" (NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS is ignored now).
- probe_overhead (logs/probe_overhead.json), one LNC2 core, wall clock:
  - trivial graph 0.086 ms/launch pipelined (0.14 ms synced) -> launch floor.
  - 8 chained 2560x2560 linears: one region 0.29/0.49/1.67 ms vs 8 regions 0.73/0.87/2.17 ms at T=1/128/2048
    -> ~0.06-0.07 ms per extra region boundary.
  - compiled GEMM 2048x2560x10240: 129 TFLOP/s; x31040: 147 TFLOP/s (catalog LNC2 peak 158).
  - Implication: engine must launch coarse regions (>= one layer); per-op L1 leaves need a measured launch term and
    an in-region vs standalone calibration.

## Collectives (scripts/probe_collectives.py, 2026-10-24)
- One process per logical core (NEURON_RT_VISIBLE_CORES=<core>, NEURON_RT_NUM_CORES=1), gloo world group,
  `torch.distributed._functional_collectives` inside a compiled region are traced into the NEFF (vllm-neuron does the
  same: gloo PGs, collectives traced, `vllm_neuron/envs.py:get_dist_backend`). `dist.barrier()` fails on PrivateUse1
  hooks; use a CPU all_reduce as barrier. `.float()` on a device tensor eagerly can fail; cast after `.cpu()`.
- Device-time slope (33 vs 1 chained all_reduce in one region, 4 cores of one chip): 12.5 us @16 KB, 63 us @4 MB;
  nccom-test on the same cores: 8.2 us @16 KB, 12 us @256 KB, 41 us @4 MB.
- Wall clock of multi-rank launches is dominated by cross-rank launch skew + host load (k=1 region: 0.06-0.12 ms
  device vs 0.6-2.5 ms wall while other jobs compile). => L1 leaves use NRT device time (`runtime.device_bench`);
  host/launch overhead is modeled separately and measured end-to-end on a quiet host.
- Trn2 refuses some cross-device rank strides (vllm_neuron/parallel/neuron_parallel_state.py: LNC2 refuses strides
  2, 8, 32 across devices; 1, 4, 16 work).

## GDN family findings (2026-10-25, details in (qwen) flashnext/neuron/ops/gdn.md)
- Every nkilib NKI kernel must be called with grid == LNC (2), even non-sharded ones: grid 1 under LNC2 ->
  `[NCC_EVRF066] NKI kernel '...' is configured with LNC=1, but neuronx-cc is using LNC=2`.
  `gdn_block_tkg` asserts grid 1 -> unusable at LNC2.
- Constant tensors (e.g. gdn_cte mask pack) baked into a region can stall neuronx-cc for > 15 min
  (Tensorizer/MaskPropagation); pass them as region inputs.
- In-place state pools: use `pool[idx]` / `pool[idx] = x`, not index_select/index_copy_ (9.4 vs 1.1 ms).
  Read+compute+write of the same pool can degrade to per-element DMA; an NKI HBM->HBM copy (custom call) is
  an effective fusion barrier (`gdn.fusion_barrier`). Indirect DMA in NKI: `ap(..., scalar_offset=<[1,1]
  int32 SBUF>, indirect_dim=0)` (`gdn.pool_gather_nki`).
- Region outputs that are views cannot be `.cpu()`'d (`Expected self.is_contiguous()`); `runtime.rel_err`
  fails on neuron bf16 tensors (`.float()` before `.cpu()`).

## Scratch storage (2026-10-25)
- /dev/md0 = RAID0 over the 4 instance-store NVMe (nvme1-4n1), xfs, mounted at /scratch (7 TB). No fstab entry:
  instance store is wiped on stop/start; recreate with `mdadm --create /dev/md0 --level=0 --raid-devices=4 ...`.
- Checkpoint copy: /scratch/models/Qwen3.8-Flash-Next (tmux `copy-model`, done marker /scratch/copy.done).
  Once copied, nrun.sh should mount /scratch/models as /models (the EBS copy stays as fallback).

## Engine slice findings (step 3, 2026-10-25; details in (qwen) flashnext/neuron/engine/README.md)
- 8-rank SPMD engine (cores 0-7, gloo, in-graph functional collectives) runs the 4-layer slice correctly in every
  region granularity; greedy ids match the truncated fp32 reference 100% (logs/engine/slice_correctness.jsonl).
- **Collective-bearing NEFF launches cost ~1.0-1.5 ms of host time each** (dispatch blocks), vs ~0.08 ms for a
  plain region, independent of how many collectives the region holds (scripts/probe_launch_cc.py,
  logs/engine/probe_launch_cc.jsonl: plain 0.075 ms; 1 all-reduce 1.0/1.5 ms at N=1/512; 2 all-reduces
  0.75/0.86 ms). Device time of a small all-reduce region is 0.2-0.35 ms. Decode steps are therefore host-bound
  (wall 2-4x device) and wall time tracks the number of collective regions, not their bytes.
- **QSA cache_write copied the whole aliased KV pool every call** (`pool.view(...).index_copy_`): decode front
  0.35 ms at 129 blocks -> 1.13 ms at 16384 blocks (~850 GB/s; logs/engine/probe_qsa_pool.log). Fixed in
  ops/qsa.py with a 2-index `pool[blk, off] = v` (flat in pool size, same results). Writes into a view of an
  aliased region input are the pattern to avoid; GDN/PLE pools use `pool[slots] = x` and are fine.
- `ple_ids_gather` (hash + gather fused) fails to compile at decode batch 2..64 ([NCC_ISIS901] SundaISel
  assertion on _xor, also visible in logs/bench/ple*.jsonl); the engine puts `gdn.fusion_barrier` between hash and
  gather at decode (exact, compiles).
- `libtorch_neuronx_lite.compile.native_backend.native_precompile()` traces all regions and compiles them in
  parallel without executing (collectives are not run), but in 8-rank processes it intermittently fails with
  `RuntimeError: posix_spawn failed: Bad address` and then poisons the cache key in-process ("Compilation
  failed for cache key ..."); compile-on-first-call with the cross-process file lock (all ranks wait for the
  winner; set NEURON_LIBTORCH_COMPILATION_TIMEOUT > 600 s) is reliable.
- NRT caps queued executions at 63 per core (NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS > 63 is clamped);
  long prefill steps of 43 regions hit "Execution Queue Full", so the engine waits every 24 launches.
- A killed `docker run` client leaves the container (and its Neuron cores) running; slice runs are named
  `slice-<port>` (scripts/slice_run.sh) so they can be `docker kill`ed.
- Host wall clock is load-sensitive: other agents' compiles (load avg 40-100) moved the op-granularity decode
  B=1 step from 9 ms to 23-26 ms while device time stayed 6 ms. Calibration rows record host_loadavg and samples.
- Engine vs lane L1 rows at identical per-rank shapes: gdn_prefill/gdn_decode/moe_block match within 0-9%
  (logs/engine/calib_lane_check.md). The lane `qsa_mixer2_*` device rows are 1.8-2.6x too LOW: runtime.device_bench
  groups by model_name (None on the lite route), so a 2-NEFF row is the median over front+back executions, not
  their sum. Use per-launch attribution ((qwen) flashnext/neuron/engine/profile.py) for multi-NEFF rows.
- Composition on the slice (36 rows): step_device = f_g * sum(isolated op rows), f_op 1.10 (in-step collectives
  wait for launch skew), f_mixer 0.94, f_layer 0.88 (each fused boundary saves ~30-40 us of per-NEFF device
  overhead at decode); wall = sum_regions max(device_r, L_r) + ~4 ms with L_coll ~0.9-1.25 ms and L_plain
  ~0.05-0.1 ms, median residual 10-12% on a loaded host.

## device_bench multi-NEFF fix (2026-10-25)
- NRT system-trace `model_name` is None on this runtime, so the old per-NEFF grouping mixed all executions of a
  multi-NEFF call into one group and reported a median, not the sum (qsa_mixer2 rows 1.8-2.6x too low, found by the
  slice agent). runtime.device_bench now attributes by launch order: k = n_exec/iters launches per call, sums each
  call, returns the median over calls. Rows from before the fix are valid only for single-NEFF timed functions.

## Sim L1 findings (2026-10-25, step 4)
- Lite-route NRT traces carry model_name=None for every NEFF, so the old `runtime.device_exec_ms` merged a
  multi-NEFF call's regions (qsa mixer2 bench rows ~2x low); per-launch attribution is required (fixed in runtime).
- libtorch_neuronx_lite caches NKI compiles under HOME but the kernel binary under NKI_COMPILE_CACHE_URL
  (default /var/tmp): containers must keep both persistent or later compiles fail NCC_EVRF059.
- BF16 weights per LNC2 rank: ~24 GB at 16 ranks (EP16, PLE 16 shards) -> does not fit 24 GiB; ~12.5 GB at 32.
- One-core-per-chip all_to_all fails at every size ("Failed to schedule neff execution. status=2").

## Full engine (step 5, 2026-10-25; details in (qwen) flashnext/neuron/engine/README.md)
- **NRT per-execution barrier is the "collective launch cost".** `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` drops the
  host dispatch of a collective-bearing NEFF from ~1.0 ms (8 ranks) / 2.3 ms (32 ranks, world all-reduce) / 3.5 ms
  (several collectives) to 0.10-0.15 ms, with identical results (scripts/probe_groups.py,
  logs/engine/probe_groups{,_nobarrier}.jsonl). The engine launcher sets it by default (FLASHNEXT_EXEC_BARRIER=1
  restores the barrier). The device then absorbs the cross-rank launch skew (world all-reduce device time 0.27 ->
  0.6-0.8 ms in the probe). Consequence: with the barrier off, a rank that reaches a collective first waits inside
  the NEFF; the default 30 s NRT execution timeout kills runs whose ranks finish first-call tracing/compiling at
  different times -> the launcher sets NEURON_RT_EXEC_TIMEOUT=3600.
- **Sub-group collectives work in-graph**: create every TP cell with `dist.new_group` on every rank and register
  the full partition with `libtorch_neuronx_lite.parallel.replica_mesh.register_mesh(pg.group_name, mesh)` (what
  vllm-neuron's NeuronGroupCoordinator does). Non-members get `GroupMember.NON_GROUP_MEMBER` (an int).
- **Compile cache was not persistent**: the lite backend caches under `~/.cache/neuron_libtorch` (HOME=/tmp/nhome
  inside the container, i.e. lost on exit). scripts/slice_run.sh now sets NEURON_LIBTORCH_CACHE_ROOT=/cache/libtorch
  (= /home/ec2-user/neuron-cache/libtorch) and mounts a shared /var/tmp/nki-intermediate-cache: cached HLO references
  NKI kernel binaries there, and a module compiled from another container fails with `[NCC_EVRF059] Kernel file
  ... does not exist on the host` otherwise.
- `native_precompile` (compile-only, parallel) worked for the 48-layer shapes in a dedicated 32-rank group on cores
  32-63 (engine/precompile.py, 9 shapes in 565 s); NEFFs depend on rank ids, not core ids, so they serve cores 0-31.
- **Slot-reset race**: the per-request slot-zeroing launch (`Engine.new_request`) must be waited on. Without it,
  ~25% of requests got wrong tokens from the first token on (any DP group, nondeterministic; with a trace sync or a
  wait after the reset never; logs/engine/full_test_same*.log). Probable cause: its slot-index input was a temporary.
- Two process groups whose NEURON_RT_ROOT_COMM_ID ports are ~100 apart (63610 / 63720) hung each other at NEFF load
  (`CCOM WARN Timeout waiting for RX ... rx_validation_result`); keep >= 1000 between concurrent groups.
- torch's default intra-op pool in 32 rank processes drove the host load average to ~1500 while loading weights;
  the launcher sets torch.set_num_threads(4) per rank.
- **lm_head gather race (split DP)**: with the TP-group all-gather of the per-shard (max value, index) pairs and the
  combine inside the head region, ~1 in 8 requests intermittently got the runner-up token (all 48 layers' hidden
  states identical across runs, ids different; reproducible run to run, independent of the NRT barrier and of host
  syncs on inputs). Moving gather + combine + world id gather into their own region fixed it (24/24 in 3 repeated
  runs, logs/engine/full_test_dbg*.log). Identical prompts in all DP groups hide cross-group bugs: test with
  different prompts per group.
- neuronx-cc 2.28 `[NCC_IRAC901] ResolveAccessConflict assertion error: parent mismatch!` on the MoE all-to-all
  region when each rank owns a single token (decode B=4 x L=2 rows over 8 TP ranks); the a2a path falls back to the
  all-gather form below 2 rows per rank.
- Block granularity: tracing a 4-layer region takes ~100-200 s per prefill shape and prefill T=2048 compiles in
  ~9-15 min; the compile-only (native_precompile) NEFFs for block granularity were not hit by the later executing
  run (recompiled, 50 min warm-up), while layer-granularity compile-only NEFFs were. Not investigated.

## Tune loop on the engine (2026-10-25, step 8; Sim tools/trn2-tune-loop, doc TUNE_LOOP.md)
- **attn TP4 runs with flags only**: `serve.py --tp 4` (world 32 -> 8 attention-DP groups of one chip each, MoE EP32)
  loaded, compiled and served at block granularity + RS/AG + MTP k=1 with no code change (ops already shard 24 Q
  heads / 4 and replicate the KV head 2x; contiguous 4-core groups are one chip). Per-rank memory fits; MTP k=1
  acceptance 0.66 (same as TP8 runs: the numerics are sane).
- **Block-granularity prefill over 16384 gathered MoE rows does not load**: dp8 x T=2048 (`--max-batch-tokens 4096
  --prefill-buckets 128,512,2048`) compiled (~10 min per shape) but every rank failed `nrt_load` of the prefill
  block NEFF with `Could not load the model status=4 message=Allocation Failure` / `Failed to load collectives for
  model` (logs/engine/serve_tune_blind_w64_chunk4096_r*.log). dp4 x 2048 = 8192 rows loads (w64 block k1). Layer
  granularity at 16384 rows is untested. The Sim's HBM check counts weights + KV only.
- **all_to_all cost depends on the layout**: at dp8 x T=512 (S = 128 rows per rank) the exact-capacity a2a prefill
  forward is 2465 ms vs 1347 ms for all_gather (+1118 ms); at dp4 x T=2048 it was +837 ms. Decode +25 ms (97 vs 73 ms).
- First-use stalls after warm-up are larger at TP4 (step 0: 8-9 s, step 1: 3-4 s, vs 1.2-2.4 s at TP8).

## Device-safety rules for NKI kernels with runtime offsets (GLM round 3, 2026-11-17)
- Round 2's decode-MoE kernel faulted on its first device call ("scatter/gather (indirect memory copy via scalar DGE)
  out-of-bound access", NEFF instructions 41-46), while the NKI CPU simulator and BIRSim ran it correctly; the service
  then sat in collectives until a 60-minute warm-up watchdog. Indirect (runtime-offset) DMAs are bounds-checked at run
  time (`oob_mode.error`), so a wrong offset is a hard NRT fault on device only.
- Use only device-proven forms (Qwen round 12 `moe_active_nki`): read a runtime index from an HBM list with an HWDGE
  `dma_copy` whose `scalar_offset` is an SBUF counter tensor updated by `tensor_scalar`; gather per-expert data from a
  2-D HBM view `[E_L, row]` with `scalar_offset=<[1,1] int32 SBUF>`, `indirect_dim=0` and a two-level pattern whose
  partition step is non-zero and which stays inside one row; replicate data needed on every partition in HBM (or load
  it to partition 0 and `stream_shuffle_broadcast` it) instead of a stride-0 partition pattern; never read SBUF at a
  loop-register offset with a compute instruction. `ops/moe_fp8_nki.py` follows these; its tests check them at trace
  time (`test_moe_fp8.py`) and in the source (`tests/test_round3_static.py`).
- The service runs every new device path once per rank before warm-up (`glmflash/service/selftest.py`, no
  collectives, the rank's own Engine weights) and exits with a distinct code per (test, failure kind), so the protected
  check's "service exited N" names the failing path within minutes; `GLM_WARMUP_STALL_S` defaults to 1200 s.
- In the NKI CPU simulator a DMA source tensor exposes its access pattern: `get_pattern()`, `offset`, `_scalar_offset`,
  `_vector_offset`, `_indirect_dim`, `_indirect_stride`, `_storage_shape`, `buffer` (used by the trace-time check).

## NKI compile / hardware rules found by the round-4 kernels (GLM round 4, 2026-11-17; CPU-side, neuronx-cc + BIRSim)
- **`fori_loop` iterations do not overlap.** The compiled engine streams contain `Block1_LoopBody_1-barrier0/1` on every
  engine and a `-drain` on Pool: each iteration ends with a barrier and a DMA drain. Loads for iteration j+1 issued in
  iteration j+1 therefore never overlap iteration j's compute (round 3's decode-MoE kernel: ~2x its weight stream per
  expert). Prefetch explicitly inside the body (`ops/moe_fp8_nki.py`: item j+1's gate|up weights stream into each block
  row as soon as item j's matmuls release it).
- **A PSUM tile written both before and inside a `fori_loop`** makes neuronx-cc fail with `[NCC_IBIR092] Live-in/Live-out
  MemoryLocation ... not allocated to MemoryType: DRAM`; give the prologue its own PSUM tile (SBUF tiles live across the
  loop are fine).
- **No tensor-tensor `nl.divide` on the engines**: the NKI CPU simulator accepts it, BIR verification rejects it
  (`TensorTensorArithOp ... s3s3d3_tt_valid_op`). Use `nisa.reciprocal` (VectorE, fp32) and a multiply. `tensor_scalar`
  accepts a unary op (rsqrt, reciprocal) only as op0 (operand0 0); ALU rsqrt runs on GpSimd only.
- **ScalarE activation tables are approximate** (NKI ISA table, trn2): rsqrt ~40000 ULP (~5e-3 relative: not for a norm
  factor), reciprocal / exp 400 ULP, sigmoid 40, silu 32. Fused mHC uses the fp32 ALUs for rsqrt / reciprocal.
- **Do not reshape a tile with one partition** (e.g. [N, ...] coefficient tiles at N = 1): the reshape produces a
  partition step of 0 and BIR verification fails (`Argument access pattern illegal partition step`); allocate small
  tiles in their final shape and slice them.
- `nisa.tensor_reduce` reduces only the trailing free axes; reduce another axis through a permuted view
  (`t.permute((0, 2, 1))`).
- TensorE transposes are bit-accurate on trn2 (bf16 in, bf16 PSUM out); one-hot bf16 matmuls into fp32 PSUM select
  values exactly. For exact fp32 broadcasts / partition sums without relying on fp32 matmul precision, split fp32 into
  three bf16 parts (x1 + x2 + x3 == x) and sum them in PSUM (`ops/mhc_nki.py`).
- The NKI CPU simulator does not catch any of the above: every new kernel test compiles to a NEFF and runs BIRSim
  (`test_moe_fp8.py` (d), `test_mhc_nki.py` (c)).

## NKI compile rules and a static per-item model found by the round-7 kernel (GLM round 7, 2026-11-18; CPU-side)
- **The `nc_matmul` stationary takes ONE free dimension.** A [128, 8, 16] view (16 contiguous columns of each of 8
  blocks) passes the NKI CPU simulator but fails BIR verification: `RHS AP can only have one free dimension` (Matmult
  input 1, AP [[1024,128],[128,8],[1,16]]); the NKI doc's "up to three free dimensions" holds for moving / dst only. A
  single strided free dim is accepted: `w.ap(pattern=[[row, 128], [8, 128]], offset=t)` (every 8th column) compiles
  with no inserted copy (COPY / CAST counts equal round 4's), and the perf-sim issues it at the same 72 ns interval as a
  contiguous stationary (micro-kernel probe). Interleave blocks by stride, not by 2-level views.
- **`nisa.tensor_scalar(..., engine=nisa.engine.gpsimd)` (two-op form, fp32 SBUF) fails ISA validation**:
  `[NCC_IINAR001] ISA validation failed: inst failed assertion check: 'opcode_engine_check'` (TensorScalarArithOp on
  Pool0). GpSimd `tensor_tensor` and `memset` compile. The simulator accepts all three.
- **neuronx-cc perf-sim gives a per-item engine table without a device.** `CompileOptions.neuronx_cc_backend_opts=
  ("--enable-perf-sim",)` (i.e. `--internal-backend-options=--enable-perf-sim`) writes
  `perf_sim.nc0{0,1}_sg00.sg0000.Block1_LoopBody_1.json` (one `fori_loop` iteration = one work item) with every
  instruction's engine, opcode, start, duration, access patterns and source line (`Block1*.json` for the prologue /
  epilogue). `test_moe_fp8.py` (d) records it per case. Opcode names there: `TensorScalarPtr` = VectorE tensor_scalar /
  scalar_tensor_tensor with a [P, 1] operand, `Matmult` = LDWEIGHTS + MATMUL; in `nc00/sg00/instruction_stats.txt`
  `UNKNOWN(0x9d)` is scalar_tensor_tensor and `UNKNOWN(0xd4)` the DMA trigger. The model lists all HWDGE triggers in one
  serial queue (~0.77 us per 128 KB refill, ~1.84 us per 512 KB down block). Calibration on round 4's kernel: modeled
  96.9 / 138.9 us per item at M 32 / 64 against ~75-80 / ~95-100 us measured in the engine; its GpSimd adds are modeled
  at ~1.9-2.7 us each against ~1 us on device (round-6 profile), so read it as a relative, pessimistic-on-GpSimd model.
- `scalar_tensor_tensor(dst=acc, data=psum, op0=multiply, operand0=col[P, 1], op1=add, operand1=acc)` is the same fp32
  multiply then add as round 4's VectorE multiply + GpSimd add: simulator and BIRSim results are bitwise round 4's.

## NKI compile / hardware rules found by the round-8 kernel (GLM round 8, 2026-11-18; CPU-side, neuronx-cc + BIRSim)
- **Several matmul accumulation groups in one PSUM tile need compiler-inferred flags.** With explicit
  `accumulate=(c > 0)` on sub-region destinations of ONE PSUM `nl.ndarray` (e.g. 16 groups of [128, 8] fp32, 4 matmuls
  each, issued group after group or interleaved), BIRSim returns correct values for the last group only; the NKI CPU
  simulator accepts it. The same program with `accumulate=None` (the compiler infers first-write / accumulate) is
  correct, as are one PSUM tile per group with explicit flags (nkilib's mla_decode_attention form) and one single
  `accumulate=False` matmul per region (rounds 4 / 7). `ops/dsa_decode_nki.py` leaves the flags to the compiler on its
  two multi-group tiles (per-row logits, denominators) and keeps explicit flags on single-group tiles.
- **Vector-offset (gather) DMAs are software-DGE only.** `nisa.dma_copy(..., dge_mode=hwdge)` with a `vector_offset`
  fails at trace time ("dma_copy_indirect only supports SWDGE, got dge_mode=dge_mode.hwdge"); moe_cte's default form
  (no `dge_mode`) compiles to the GpSimd-generated `qPoolDynamic` queue. Scalar-offset reads stay on HWDGE.
- **BIRSim aborts on nkilib `find_nonzero_indices`** (`[NCC_ISIM019] Uninitialized read` at find_nonzero_indices.py:516:
  its TensorE transpose reads the unwritten columns of a 16-strided staging tile, whose rows nonzero_with_count never
  consumes). It compiles to a NEFF; check its values under the NKI simulator (`test_dsa_decode_nki.py` (a) / (f)).
- fp32 TensorE transposes (`nc_transpose` of an fp32 [128, n] tile into fp32 PSUM) compile and are exact in BIRSim; the
  kernel uses them only for the softmax max, where any consistent shift is exact math.
- BIRSim is the CPU-side gate that caught the PSUM rule above: run every new kernel through NEFF + BIRSim against an
  fp32 reference (here `test_dsa_decode_nki.py` (f)), not only the simulator.

## NKI compile / hardware rules found by the round-9 KDA prefill kernel (GLM round 9, 2026-11-18; CPU-side)
- **GpSimd must not consume the SBUF copy of a PSUM tile.** The NKI compiler forwards a plain PSUM -> SBUF
  `tensor_copy` into its consumer; a GpSimd `tensor_tensor` reading such a copy failed neuronx-cc with
  `[NCC_IBFD004] non-PSUM engine accesses PSUM memloc` (GpSimd cannot access PSUM). The NKI simulator accepts it. Keep
  GpSimd on tiles computed by an instruction that is not a plain copy (or move the op to VectorE).
- **GpSimd `tensor_scalar` with `nl.minimum` (one-op form) fails ISA validation** (`[NCC_IINAR001] ... 'opcode_engine_check'`),
  like round 7's two-op form; the one-op `nl.rsqrt` form (round 4) is the only GpSimd tensor_scalar the kernels use.
  GpSimd `tensor_tensor` (multiply / subtract, SBUF operands, free-axis broadcasts) compiles and matches BIRSim.
- **The default NKI -> NEFF flow keeps program order on every engine.** `CompileKernel._compile_opts()` (the path
  `wrap_nki` kernels take, also inside the lite runtime) applies `disable_backend_optimizations()`
  (`enable-instruction-scheduling=false`, `enable-linear-scan-allocation=false`) unless `NKI_COMPILE_MODE` is set.
  Unrolled loop iterations therefore overlap only as far as the program interleaves their instructions: in the round-9
  kernel's perf-sim every 64-token chunk ran after the previous one finished (~32 us each), with every engine idle
  ~35-70 % of the span. Software-pipeline explicitly (emit iteration i+1's independent work between iteration i's
  dependent steps) to get overlap; DMA loads of later iterations do run ahead.
- fp32 TensorE transposes (`nc_transpose`, fp32 in, fp32 PSUM) and fp32 `nc_matmul` (fp32 stationary and moving) compile
  and match the NKI simulator in BIRSim (round-9 kernel: z within 7e-5, the fp32 state within 6e-7 after 32 chunks).
- `tensor_tensor_scan` over a [P, G, 64] tile scans the flattened free axis; `data0 = 0` at each segment's first column
  (op0 multiply, op1 add, initial 0) restarts the running sum per segment (per head), in one instruction.
- 0/1 masks with block structure (e.g. "row block 2m, column block 2m+1" at block size bs) are not affine in the
  partition index, so one affine_select cannot build them; E O^T over 0/1 bf16 indicator tiles (two affine_selects
  each) on TensorE builds them exactly (integer sums in fp32 PSUM), once per kernel.
- perf-sim cost model (neuronx-cc 2.28, trn2): every matmul / transpose ~165 ns + ~0.42 ns per moving column,
  independent of fp32 vs bf16 (fp32 is 4x slower per column on the device: read fp32-heavy TensorE time as a lower
  bound); VectorE ~160 ns + ~1 ns per element per partition, so a [64, n] tile costs as much as a [128, n] one.

## The numerical reference of an NKI port is the compiled torch path (GLM round 10, 2026-11-18; Tick 10 on device)
- **neuronx-cc drops the bf16 rounding of a GEMM output that is upcast at once.** `F.linear(a_bf16, w_bf16).float()`
  reads as a bf16 rounding of the product (CPU torch performs it), but the compiled region keeps the fp32 product: the
  device KDA torch block matched the CPU math with its gate products `f_b(f_a)`, `g_b(g_a)` in fp32 (state rel 3.3e-6),
  not the source's bf16 rounding (4.3e-4). Round 9's NKI kernel followed the source text, rounded both products to
  bf16 and doubled the long-context passkey misses (15 / 128 against 7 / 128), enough to flip the evaluator's
  0.81-logit isolation prompt. Round 10 keeps both tiles fp32 (`ops/kda_prefill_nki.py`, `gpb` / `gbb`).
- Port against the compiled path: read which casts the compiled region keeps (Tick 10's
  `campaigns/glm8k1k/round10/tick10/kda_torch_semantics.py` compares the device block with CPU variants that differ
  only in where a GEMM output is rounded), and give every new kernel a startup case that runs it and the compiled torch
  block on device on the same inputs (`selftest` kda_vs_torch). On CPU, stand in for the compiled block with the
  variant the device matched (`glmflash/neuron/tests/kda_compiled_torch.py`).
- Size such a case's inputs so the wrong variant misses the limit by a margin on every shard: on real-scale rows the
  bf16-vs-fp32 gate difference was only 0.5-2.4x the state limit (1e-4); rows x5 give 6.2-24x. A bf16-rounded output
  of the compared block (here the o_proj partial) caps how far a sub-ulp perturbation shows in it (~2x the 1.5e-3
  limit at any input scale): carry the discrimination on an fp32 output (the state).

## NKI rules and facts found by the round-11 KDA decode kernel (GLM round 11, 2026-11-18; CPU-side: simulator, BIRSim)
- **A PSUM tile reused for a later group of matmuls ACCUMULATES onto the earlier group when the flags are inferred.**
  With rotating, preallocated PSUM tiles (`[nl.ndarray(..., buffer=nl.psum) for _ in range(2)]`) and `accumulate=None`,
  row b + 2 of the decode kernel added its products onto row b's (the NKI CPU simulator: rows 0-1 exact, every later row
  ~100 % wrong). Allocate a fresh PSUM tile per matmul group (`nl.ndarray` inside the per-row function; the allocator
  reuses the banks) and leave the flags to the compiler (round 8's multi-group rule); SBUF tiles can rotate freely.
- **Single-partition matmul operands start on a quadrant boundary.** An operand of 1..32 partitions must start at
  partition 0 / 32 / 64 / 96 (the start-partition rule of the arch guide), so `x[n:n + 1, :]` of a transposed
  `[N, 128]` tile is not a legal K = 1 operand for n not in {0, 32, 64, 96}. To put four per-head rows where K = 1
  matmuls can use them, write the four columns into a zero-padded `[128, 128]` tile at columns 32 h and transpose it once
  (row h lands on partition 32 h; the zero rows are free). `ops/kda_decode_nki.py` does this for u and k.
- **Vector-matrix products: the matrix is the stationary.** `S^T [m_u, m_o]` with S `[128 k, 128 v]` fp32 as the
  stationary (fast weight load) and the two vectors as the moving `[128, 2]` costs one weight load + a 2-column matmul
  (MM_INIT_LATENCY-bound) instead of a 128-column fp32 moving pass (4 cycles per column), and leaves the results as
  columns over v on the partitions, where every row's u / o arithmetic is one batched VectorE instruction.
- **The perf-sim merges the HWDGE trigger queues.** DMAs issued with `engine=nisa.engine.sync` and `engine=
  nisa.engine.scalar` both appear on one serial `SyncDMA0` track (~0.6 us per 64 KiB, ~1.3 us per 256 KiB), so a
  DMA-heavy kernel's span is DMA-paced in the model whatever the queue split. The compiler also placed static stores of
  the default `dma_copy` form at the END of that queue even when the program issues them early (the round-11 new-conv
  stores ran last); an explicit `dge_mode=hwdge, engine=` moves them, but no device-proven kernel issues a static DMA
  that way, so the round-11 kernel keeps the default form for every static DMA (HWDGE only on its scalar-offset reads).
- **CPU harness of a region that writes its inputs: `.to("cpu")` does not copy.** A self-test region that writes the
  pools in place (`pool[slots] = new`) mutates the host tensors in the CPU emulation, so the next region would see the
  first one's writes; pass `tensor.to(dev, copy=True)` (on device `.to` copies anyway).
- **One decode step separates bf16 from fp32 gate products less than a prefill chunk.** On the self-test inputs (layer
  4, every tp-8 shard) the state moves by 1.5-2.7x the 1e-4 limit at input rows x1 and saturates at ~5-8x by x10 (the
  2048-token prefill reached ~24x): the step touches the state only through e^g and u. The decode case ships rows x10.

## Round 13 (GLM, 2026-11-19): deterministic MoE placement, fp32 cross-rank sums, prefill chunk 4096 (CPU-side)
- **Expert placement without replicas keeps round 11's shapes.** The shipped table (`ops/moe_placement.json`, a byte
  copy of Tick 13's `placement_r13.json`) gives each EP rank 9 experts per MoE layer; the per-rank placement enters the
  graph only as a `slot_ids` [9] fp32 tensor (one graph for all ranks), and the slot mapping is one fp32 compare +
  `where` (exact: the top-8 ids of a row are distinct). Round 12's 10-slot replica path was nondeterministic on device;
  no kernel shape changes here. A CPU replay of the evaluator-seed routing dump through every rank's production mapping
  reproduces the table's statistics exactly (max active experts per rank 5.833 / 7.063 at M 32 / 64; contiguous 6.335 /
  7.529).
- **fp32 partials at the source cost no cast op.** `.float()` directly after the producing F.linear (shared expert /
  dense FFN shard, KDA `_output`, the NKI prefill and decode blocks, DSA's o_proj) is compiled by neuronx-cc as an fp32
  GEMM output (Tick 10's rule); the routed MoE partial is fp32 already, so routed + shared needs no final cast. Casting
  around a collective instead (Tick 12's diagnostic) cost +2.0 ms per 8-row decode step. The embedding's reduce-scatter
  stays bf16 (one nonzero shard per token: the sum is exact).
- **The fused hc_post takes an fp32 y with one change.** `hc_post_tkg` allocates its y tile in y's dtype: the static DMA
  pattern is in elements, the fp32 tensor_tensor FMAs are unchanged, and the output keeps its one bf16 rounding; the
  simulator and neuronx-cc + BIRSim give bitwise `hc_post_torch` with an fp32 y (`test_mhc_nki.py`).
- **CPU check of the engine's region bodies.** With `engine._rs` replaced by a recorder (a one-rank group: the
  reduce-scatter of one partial is the partial) and `_ag` by the identity, the unchanged region bodies run on CPU with
  real layer shards and the fused mHC / KDA / DSA kernels under the NKI simulator (`tests/test_round13_static.py`):
  every FFN / KDA / DSA reduce-scatter input is fp32 at decode and prefill sizes.
- **Determinism self-test.** After warm-up and before the cap probe, every rank runs the same 4096-token chunk into
  slots 1..16 of every group (16 prefill steps) and the same decode step at B 16 / B 8 (pos 4096, distinct tokens)
  twice from identical states, restored by re-prefilling the slots (the DSA caches below pos 4096 equal the prefill's;
  the step rewrites pos 4096 before it reads it, so only the KDA states needed restoring; re-prefilling restores both).
  The step's outputs are the rank's final streams (`StepHandle.streams`: a reference, no copy or sync in serving) and
  the ids; the local verdicts are summed over the replica's gloo world (`worker.replica_failures`), so one
  nondeterministic rank fails every rank with the case's code (48-56). ~48 prefill + 4 decode steps (~1.5 min on device
  at ~1.7 s per 4096-token prefill step).

## Round 14 (GLM, 2026-11-19): the DSA decode front in NKI (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim)
- **`nonzero_with_count` writes only partitions 0, 16, ..., 112** (one row per GpSimd core) and leaves every other
  partition of its destination untouched: zero the destination first when a later instruction (here 4 fp32 transposes of
  the first 512 entries) reads whole partitions (BIRSim flags the uninitialized rows otherwise, as with nkilib's own
  staging tile in round 8). Its input row must sit on partition 16 r in index order: a 0 / 1 mask in column 16 r of a
  [128, n, 128] bf16 tile, n bf16 TensorE transposes and one PSUM eviction into an fp32 tile (the eviction may write a
  permuted view: `x.reshape((P, 128, NT))[:, :, t0:t1].permute((0, 2, 1))`). perf-sim models the instruction at ~0.1 us.
- **An exact radix select over fp32 keys without integer arithmetic.** With the running key L XOR'ed into its fp32 image
  (L = key ^ (sign ? 0x7FFFFFFF : 0); 0 or -1 after the sign pass), every candidate's image is `L ^ (c << sh)` because
  the candidate bits are disjoint from L's set bits, and the update is `L ^= digit << sh`: only xor / shifts on int32
  tiles and `.view(f32)` bitcasts, no arithmetic on keys (`nki.api.shared`: arithmetic ALU ops and int <-> int
  conversions go through fp32, exact only below 2^24). `iota` of small ints + `left_shift` builds the candidate offsets;
  `tensor_reduce(add)` into an int32 dst gives the digit (small counts). Rows with too few finite values may compare
  against NaN images; their result is overridden.
- **Broadcast operands on both sides of a tensor_tensor** (stride-0 free dims on data1 and data2: [128, Bp, T, NT] from
  vals [128, Bp, 1 -> T, NT] and thresholds [128, Bp, T, 1 -> NT]) compile and match the simulator in BIRSim.
- **perf-sim: GpSimd `tensor_tensor` is ~10x VectorE** ([128, 512] fp32 multiply 4.9 us vs ~0.55 us), so the first front
  draft was GpSimd-bound in its score epilogue; it runs on VectorE (the round-7 note: GpSimd ops are modeled pessimistic,
  but ~1 us on device is still slower). fp32 TensorE transposes ([128, 128]) and fp32 matmuls (stationary [128, 128],
  moving [128, 32]) issue every ~0.12 / ~0.08 us; a radix pass at 4-8 rows per program is ~2.1-2.4 us, half of it the
  fixed cost of its 8 dependent instructions (compare, count, ones matmul, >= 512, digit, shift, xor, thresholds), so 3
  key bits per pass win at 4 rows and 2 bits at 8 (`RADIX_BITS`). The modeled HWDGE track runs a 590 KiB pk half-row read
  in ~3.3 us (~2 us apart when queued): a 16-row front is pk-read-bound until ~37 us.
- **`wrap_nki` static kwargs** (`n_pools=`, `debug=`) are compile-time constants; a static flag can add kernel outputs
  (the debug scores / selection), the production call returns three.
- **The numerical reference is the compiled block (round 10's rule), operand by operand.** The front takes the exact
  fp32 tensor `scores` feeds its matmul (`dsa.score_operands`), so whatever the compiler keeps for q_idx both fronts see;
  the self-test logs which CPU variant (fp32 / bf16-rounded q_idx) the device's torch scores are closer to. NKI vs torch
  scores differ by <= 2.3e-7 rel per row (the head sum's order); selections can only differ at near ties, which the
  startup case avoids by re-seeding on the torch block's own scores (gap < 1e-5 of the row max: ~1 re-seed per 2-4
  cases on CPU).

## Round 15 (GLM, 2026-11-19): the prefill FP8 MoE kernel (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim)
- **A vector-offset DMA skips a -1 pad only if row -1 lies outside the tensor.** The out-of-bound check of an indirect
  DMA is on the final address within the whole HBM tensor, not on the index: with one scratch tensor [3M, I] and a
  static plane offset `plane * M * I`, a -1 id of plane 1 or 2 addressed the previous plane's last row (valid memory),
  so `oob_mode.skip` wrote the pad row's garbage there and slot s + 1 overwrote slot s's h of row M - 1 (the NKI
  simulator reproduces it; small CPU tests at M 1 / 127 / 129 / 1025 caught it, larger random ones mostly did not: the
  last row must be routed to the earlier slot). Give every indexed array its own tensor and use static offsets on
  indirect DMAs only as column offsets inside a row (`ops/moe_fp8_prefill_nki.py`: three h planes, `p * H/2` / `p * I/2`
  column offsets, row offsets never).
- **SBUF budget: the compiler reserves 16 KiB per partition for dynamic-DMA scratch** (`--dynamic-dma-scratch-size-per-
  partition=16384` in the neuronx-cc log), so a kernel has ~176 KiB of the 192 KiB; the prefill kernel's static
  allocation (a 128 KiB BF16 weight panel + rings and tiles) is exactly that and M-independent (every row count compiles
  with the same allocation). No spills (`LayerSpill: To Spill 0`).
- **`nki.jit(mode="trace")` is deprecated and its mode ignored** in this NKI (a DeprecationWarning): the inherited
  vLLM-Neuron wrapper's `nki.jit(mode="trace")(f)` is `nki.jit(f)`; nkilib's `find_nonzero_indices` / `indexed_flatten`
  are wrapped `nki.jit()(f)` exactly as before, so their NEFFs are the device-proven ones.
- **36 sequential single-level `fori_loop`s in one kernel compile** (one `register_alloc` + `register_load` per loop,
  each bound loaded from its own [1, 1] SBUF tile right before the loop; PSUM tiles allocated inside each body) and run
  under the simulator and BIRSim, including zero-trip loops and `core_barrier`s between loops (run 01's candidate ran
  5 such loops, zero-trip ones included, on device).
- **perf-sim costs** (neuronx-cc 2.28, trn2): VectorE `tensor_tensor` fp8 x fp32 (stride-0 broadcast) -> bf16, 1024
  elements per partition: 690 ns; ScalarE `activation` copy x per-partition scale on a 128-element block: 278-384 ns
  (fixed cost dominated: 8 blocks per VectorE instruction are ~4x cheaper per block); 512-wide bf16 matmuls: ~0.26 us
  each in a dense sequence (TensorE union 39.6 us for 128 matmuls + 32 transposes); static [128 x 1 KB] weight DMAs
  modeled at ~127 GB/s on one track (Tick 15 measured ~287 GB/s for static descriptors on device).
- `local_affinities` (one fp32 compare per top-k column) on device is the prefill slot mapping; the self-test's
  `moe_prefill_router` case requires its output to equal the plain-Python table mapping bit for bit (as the decode
  cases do for `local_affinities_dense`).

## Round 16 (GLM, 2026-11-19): the prefill FP8 MoE kernel with a sliced 32 KiB panel (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim, device-free region compiles)
- **A standalone NEFF build does not see a production region; compile the region itself, device-free.**
  `scripts/region_compile_gate.py` runs the lite native backend (dynamo -> AOTAutograd -> StableHLO -> neuronx-cc, trn2,
  LNC2) on `meta` tensors under `compile_only(CompileOptions(target="trn2", logical_nc="2"))`, `lite_compile_only()` and
  `native_backend.native_precompile()` with NEURON_RT_FAKE_INSTANCE_TYPE set: no NRT, no device tensor, every cache /
  temp / debug dir under /tmp (the image's TORCH_NEURONX_NEFF_CACHE_DIR, NKI_TRACE_CACHE_URL, TMPDIR etc. point at
  /opt/... and are overridden). It reproduced round 15's device failures exactly (the self-test region's [NCC_IGCA040]
  at the same instruction id as the device log), in 25-45 s per FFN region and ~3-4 min per prefill layer region on 4
  vCPUs. The layer bodies take rank 0's real shards moved to `meta` and shape-keeping stand-ins for `_ag` (repeat) /
  `_rs` (slice); the retained code's KDA layer region compiles there.
- **neuronx-cc's SBUF spill report needs a debug-level log**: NEURON_CC_FLAGS=--logfile-verbose=debug writes
  `[SB_Allocator]: SB spills = N tensors` per NeuronCore, `LayerSpill: To Spill N` and `Allocating <memloc> to
  [lo,hi)x[p0,p1)` for every placement (~0.1-0.5 GB per region). Spills of an NKI kernel's memlocs carry its instruction
  id (`inst__I-N-0:_mem_..._SpillSave` / `_Reload`); a big XLA region spills hundreds of its own tensors routinely (the
  retained KDA prefill layer region: 671 / 628), which is not a kernel problem.
- **Write every tile a dynamic loop reads before the first loop that may run zero times.** The prefill kernel's row
  loops read the panel / x^T / h^T that only the weight loops (trip count 0 or 1) write; the coloring allocator then
  treats those reads as reaching the kernel's entry and keeps the tiles live from the START OF THE ENCLOSING REGION. In
  the FFN region that cost nothing visible; in the KDA prefill layer region the 32 KiB panel sat under the attention
  kernels' buffers (every other kernel's SBUF moved above it) and the kernel's scale tile could not be placed:
  [NCC_IGCA040] at the `nc_stream_shuffle` (round 15's kernel had ~140 KiB of such tiles, a likely reason it failed even
  in the FFN region; not separately tested). One full `memset` of those tiles before the loops fixes it (the layer
  region then compiles with fewer SB spills than the retained code's and no kernel memloc spilled). Tiles written and
  read inside one body need nothing; tiles memset for finite pad rows (rows, h rows, old) were already bounded.
- **The coloring allocator can place a tile on the bytes of a loop-carried tile written earlier in the same body.** x^T
  for the next 128-row tile is written at the end of iteration j and read by iteration j+1's matmuls; the [128, 1] int32
  offset tile of the h scatter, written after it, was placed on x^T's bytes (BIRSim [NCC_ISIM019] uninitialized read,
  only at H 4096 and only when an expert has >= 2 tiles: M 300 "partial" passed, M 300 "hot" failed). Round 15's kernel
  had the same order and passed BIRSim (a different placement). Write a loop-carried tile LAST in its body, and run
  BIRSim on multi-tile routings at the production H. Both flows run the same walrus allocator (`--allocator coloring
  --policy 3 -O2`), so the standalone BIRSim is the check for the region too (BIRSim inside the region flow wants the
  region's inputs as value_inputN.npy in neuronx-cc's temporary program dir).
- **Slicing a resident panel costs TensorE re-transposes, not bytes.** With gate|up in four 256-column I-slices every
  tile's x is gathered and transposed four times (32 bf16 transposes per slice-tile): perf-sim per slice-tile GU 14.9 us
  (TensorE 12.8: 32 matmuls of 512 + 32 transposes), DN 13.0 us; per expert and program 4 x GUw 20.1 + 2 x DNw 17.3 us
  of weight phases; per call 2.3 ms at M 4096 and 5.4 ms at M 16384 on a critical-rank routing (round 15's 128 KiB
  panel: 1.95 / 4.27 ms modeled), against cte_hybrid's measured 5.9 / 11.97 ms. An HBM x^T cache would remove the
  re-transposes but needs runtime-offset writes (not device-proven).

## Round 17 (GLM, 2026-11-20): the fused KDA decode kernel and the mHC block boundary (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim, device-free region compiles)
- **A decode projection streamed in-kernel needs the weight tile as the stationary to come out channel-major.** With
  the load-time layout `w_in_t[p, t, k, 128 kt + n]` (each partition's 32 k-tiles of a 128-column n-tile contiguous,
  8 KiB) one `[128 x 8 KiB]` DMA per tile feeds 32 matmuls (stationary `[128 k, 128 n]`, moving x^T `[128 k, B]`, fp32
  PSUM in k order), and the result `[128 n, B]` is already the conv window's channel-major tap and the gate operand;
  the token-major orientation (x^T stationary, 512-column weight moving: nkilib qkv_tkg's) would need transposes back
  for every q / k / v / f_a / g_a column. o_proj the other way round: z `[128 ch, B]` stationary, o_proj^T `[128 ch,
  512 out]` moving, so the partial comes out token-major for its store.
- **`nl.program_id(0)` is a Python int per program in both the NKI simulator and the neuronx-cc flow** (`CompileKernel`
  traces each LNC program separately): program-specific branches (`if s % nprog != pid`) and free-dim indexing with the
  program id are fine.
- **A fixed-size weight ring can stage the activations too.** x `[B, 4096]` is staged in the ring's last slot for its
  bit-exact transposes before that slot's first tile; the o_proj^T heads refill the slots the last in-projection tiles
  release. Every ring DMA is issued in program order right after the matmuls that free its slot, so no trigger waits
  on a later instruction of its own engine.
- **A rotating row ring needs its refills placed after the consumer in program order.** The states sit in an 8-row
  ring; row b >= 8's scalar-offset read is issued right after row b - 8's store (SP queue). A refill issued early on the
  ACT queue would block ScalarE behind a DMA that waits for ScalarE's own later work (deadlock); the SP queue only
  blocks other SP triggers.
- **The in-projection's fp32 accumulation order shows as > 1 ulp differences near zero.** Kernel (32 PSUM-accumulated
  k-tiles) vs a CPU GEMM: ~0.01-0.03 % of yin's elements differ, by up to 20 ulps where the sum cancels; every excess
  beyond 1 ulp is < 2^-27.5 sum_k |x_k w_k|. A per-element check must allow for that (`selftest.inproj_check`: 1 ulp +
  2^-16 sum|x w|), or it fails correct kernels.
- **perf-sim prices a short-moving matmul at ~0.17 us** (device ~27 ns, round 8): the fused kernel's 480 in-projection
  matmuls dominate its modeled span (B 16: ~133 us), and its DMA track lists the default-form static DMAs as SWDGE and
  serializes them with the HWDGE reads. Read the span as a TensorE-pessimistic model; the device estimate in kda.md is
  built from DMA bytes and device rates.
- **The round-4 mHC kernels refactored into helpers keep their instruction streams.** Traced per program thread under
  the simulator (the simulator runs the two programs concurrently: compare per-thread sequences, not the interleaved
  log), hc_pre_tkg / hc_post_tkg emit the same instructions with the same operands as before; the fused kernels call
  the same helpers, so their coefficients and streams are bitwise the unfused kernels'.
- **Region compiles stay small at decode.** The decode layer regions with the fused kernels compile device-free in
  11-35 s with 0 SB spills, 0 kernel spills, 0 layer spills (`scripts/region_compile_gate.py`, round 16's gate with the
  decode and self-test regions added).
- **The gate's debug log level is not neutral for every region.** With NEURON_CC_FLAGS=--logfile-verbose=debug (the
  gate's default, for the SBUF spill report) the torch KDA decode block (impl "torch", gathering `pool[slots]`: round
  11's self-test reference, compiled and run on device in rounds 11-16, and round 17's reference from yin) fails
  neuronx-cc with `[NCC_IMGN901] MacroGeneration assertion error`; without the flag the same regions compile. Gate such
  regions with `--cc-flags ""` (a compile check without the spill report); every region holding a new kernel compiles
  with the debug log.

## Round 18 (GLM, 2026-11-20): rounds 16 + 17 merged; the prefill FP8 MoE kernel restructured from an on-device profile (device: NRT device time, NTFF device profiles; CPU: simulator, device-free region compiles)

First round with on-device measurement by the implementer (SUPERVISOR_GUIDANCE-20261120). Facts found on the device:

- **A `nl.fori_loop` iteration ends with an engine barrier and a DMA drain.**
  - Per iteration, the critical path is the whole chain: tok read -> gather -> transposes -> evacuation -> scatter ->
    barrier. TensorE work alone does not set it.
  - Round 16's gate|up row iteration took 20.6 us with its matmuls done at 8.9 us.
  - Carrying the row ids one tile ahead makes the next tile's gather the iteration's first DMA. It then lands under
    the matmuls: 17.0 us per iteration, bitwise the same outputs.
- **A kernel's dynamic DMAs share one queue (`qGpSimdDynamic`).** Every dynamic DMA of the prefill kernel goes through
  it, except the HWDGE tok reads (`qSyncDynamicHW`): the weights, gathers, scatters and the static init copy. FIFO order
  holds across 16 DMA engines.
  - A 128 MiB copy issued first is head-of-line for everything behind it.
  - In round 16, the 18 trip-count loads waited behind the `out <- sh` copy: ~0.93 ms of dead time per call at M 16384.
- **An HWDGE `dma_copy` blocks its issuing engine's sequencer until its descriptors are queued.**
  - On the ScalarE, the 8 copy DMAs held the ScalarE for ~755 us.
  - The weight phases' ScalarE dequant then waited just as long, so the move gained nothing.
  - Only issue HWDGE DMAs on an engine with nothing else to do meanwhile.
- **The compiler hoists independent TensorE work across the matmul chunks.** An `nc_transpose` writes PSUM, not the
  stationary tile, so it may run before independent matmuls in the same body.
  - Round 18's down body had the next tile's h^T transposes between its two 512-wide chunks. They waited for a late
    h-rows gather and stalled the second chunk by ~5 us.
  - Fix: issue the gather that feeds hoisted PE work first.
- **TensorE throttles.** For ~35% of the kernel's span the PE ran at a 50% utilization limit
  (`throttle_activity_1_avg_util_limit = 0.5`).
  - A 512-column bf16 matmul measured a 379 ns median: about half the 2.4 GHz rate.
  - A 128-column transpose measured ~229 ns (when not pipelined).
- **Profiling recipe that worked.**
  1. `neuron-explorer view -n <region.neff> -s <profile_nc_0_session_0.ntff> --output-format json --output-file x.json`.
     It gives every instruction with its engine, timestamp, duration and `nki_source_location` (file:line), plus an
     `active_time` table per physical core; ~0.9 GB for 2 calls of the 9 ms kernel.
  2. `--output-format summary-json -d <session>` gives the summary.
  3. The NEFF comes from wrapping `native_backend._resolve_neff`.
  4. After a capture, ~2.55 GB of profiler memory stays on the core until one plain run on it.
- **Round 18's measured result** (same device session; ops/moe.md "Round 18" has the tables).
  - **Prefill MoE kernel alone**, layer 3, critical rank, M 16384: 8.93 -> 8.28 ms, bitwise equal to round 16's kernel
    in all four cases: M 4096 / 16384 x real / hot-expert routing.
  - **`ffn_partial` region:** 11.37 -> 10.86 ms.
  - **Composed prefill step** (region probe, 4096 tokens, ctx 4096): 1,711.4 ms (plain merge, round 16's kernel) ->
    1,651.2 ms; KDA+MoE / DSA+MoE layers 38.48 / 40.70 -> 36.95 / 39.53 ms.
  - **Round 17's decode is carried unchanged.** The merged decode path is code-identical to `23718f7`. The decode
    probe's KDA+MoE / DSA+MoE layers match round 17's probe within 0.02 ms per layer.
- **Decode probe totals pick up host load in the forward's first regions.** Run with neuronx-cc compiles and test
  suites on the host, the embed region read 0.49 ms and the three dense layers +0.10 ms each, against round 17's quiet
  probe (embed 0.22 ms). Total +0.9 / +0.7 ms at 8 / 16 rows, with unchanged code. Run decode probes on a quiet host.

## i15 plan 41 (GLM, 2026-11-23): one 8192-row prefill chunk per request, native M 32768 prefill MoE

- **Change.** `settings.CHUNK` 8192 (was 4096): an 8k1k prompt (prompt[:L-1] <= 8191 tokens) is one prefill step per DP
  group instead of two. The prefill FFN then gathers M = 32768 rows: `moe_prefill_map_nki` compacts it in two 16384-row
  pieces (SBUF holds one piece at a time, as at M 16384) and one `moe_fp8_prefill` call runs every tile (its SBUF is
  M-independent; its HBM scratch grows with M). mHC prefill kernels serve 1024 rows per rank (`PF2_GROUP`).
- **Device job 1 (j90, cdd31641, one replica, service-path walls, random-token prompts, 6 rounds x 2 seeds).** Per
  request set: 4096 c0 + tail 678.3 + 674.2 = 1352.7 ms; one 8192 step with the MoE as two M 16384 calls ("split")
  1402.3 ms (the concatenation and the second shared GEMM / map cost more than the saved launches); native one call
  1227.8 ms (-124.9 ms, -9.2%). Rank-0 device ms per request set (pair / native): MoE FFN regions 715.8 / 612.7, KDA
  attention 431.0 / 410.2, DSA attention 164.0 / 158.0, dense FFN 22.5 / 29.8; busy 1337.8 / 1213.9. Native vs split
  final streams bitwise on all 32 ranks; the first 16 decode ids of every group equal across pair / split / native;
  native repeat bitwise. Free HBM (allocate-until-refused, 4096 + 8192 graphs loaded): 4.1-4.4 GiB per rank.

## gpu-mtp plan 4 stage 3 (task glm-8k1k-i15-gpu-mtp, 2026-11-25): the C 128 MTP k = 1 service

- **What runs.** `settings.MTP_K` 1 by default (GLM_MTP=0: the plain engine). The decode phase of a wave runs one spec
  ITERATION per launch (engine/spec.py): pair i of a DP group = request slot i + 1, rows (y at c - 1, draft d1 at c),
  bucket 16 / 32 rows per group (`EngineConfig.spec_rows`); prep (rows gathered from the previous iteration's device
  outputs, dead pairs masked to scratch slot 0) + embed, the 45 layers with the KDA pair kernel
  (`kda_decode_in_place_pair`; request slot s owns KDA slots s, s + 16, s + 32), head, then `r_spec_mtp` (device
  acceptance a = use ? a_in : d1 == g0 per pair, toks, the MTP layer over the same rows on its own DSA caches) and
  `r_spec_next` (MTP head combine, next ids / positions / KDA slots, info (a, toks) all-gathered over the world).
- **Modes.** real / synthetic differ only in the per-pair `use` / `a_in` inputs (`SynAccept` error diffusion over the
  run, settled with what each read iteration really committed: zombies and max_tokens truncation included). Both
  modes pipeline identically: `worker.serve_spec` launches iteration n + 1 from n's device outputs before reading n;
  the scheduler plans n + 1 from read-back state only (live = not done and n_out + 1 < max_tokens).
- **MTP layer** (checkpoint layers.45): `spec.shard_mtp`, the MoE on layer 44's placement tables
  (`moe_placement.table_layer`), replicated eh_proj (64 MB per rank), its DSA caches 17 slots. Hidden = the final
  normed hidden (c1-mtp's GLM_MTP_H=normed).
- **Stage 3c (MTP prompt prefill).** Every prefill step runs `r_mtp_fill` (the MTP layer's cached projections of the
  chunk rows: token t + 1 from the chunk / `PrefillChunk.nxt`, the main final hidden; latent, indexer key, gate, pooled
  keys over [:C]). With MTP the scheduler prefills prompt[:L - 2] (L >= 3) and the first iteration verifies the
  prompt-tail pair (prompt[L - 2], prompt[L - 1]) with a fixed to 1 (use 1) in both modes; it commits g1 only (the
  first token) and its MTP row 1 gives the first real draft. L <= 2: a dummy first draft (synthetic a 0).
- **Counters.** /state.spec sums every replica's scheduler stats: verify steps of live requests, committed tokens
  (bonus included, truncation excluded), drafted = steps x 1. /config: mtp_draft_tokens 1, mtp_al (GLM_MTP_AL_TABLE).
- **Self-tests.** kda_pair (codes 75-77, before warm-up: pair kernel vs two served in-place steps, B 16 / 32) and
  determinism_spec (78-80, after warm-up: 3 iterations twice from identical prefilled states, info and streams
  bitwise, info consistent with the verify's greedy ids). The cap probe times the full-width spec iteration (32 rows,
  ctx 8704 / 9216) against the same 70 ms limit.
- **CPU evidence.** tests/test_gpumtp_spec.py (device helpers vs host rules, the worker loop on the stub's spec model:
  real mode == greedy with EOS / max_tokens / cancels / several waves, synthetic AL within 0.2%),
  tests/test_gpumtp_service_stub.py (service + task evaluator mtp.py: declared, verify_real, verify_synthetic at C 128).
  A CPU eager smoke of the regions (world 1, DSA / FFN stubbed) checked the glue indexing and the fill's writes.
- **Device:** j14 / j15 refused (leaked device memory on neuron0 cores 4/5). j16 (92313683, one replica): build OK,
  kda_pair bitwise, spec32 sync 56.75 / pipelined 51.37 (real) / 51.1 (synthetic) ms, decode16 sync 38.11 ms; then
  rank 1 died in the e2e phase's FIRST 8192-row prefill: NRT_RESOURCE in nrt_tensor_allocate (an 8 MiB output of
  kda_prefill_attn_mhc2), the LNC2 HBM at 23.93 of 24 GiB: tensors 21.86 GiB (weights 18.36 GB + pools 3.91 GB =
  20.74 GiB, the rest the prefill's in-flight outputs and the allocator's segments), the shared scratchpad 1.81 GiB
  (the M 32768 prefill MoE NEFF alone reserves 1.76), code / rings / collectives ~0.27 GiB.

## gpu-mtp plan 4 stage 3d (2026-11-25): the OOM, the KDA ring of 2, device memory

- **Root cause (not a probe artifact).** MTP adds ~1.2 GiB per rank of persistent tensors on top of the base engine
  (the MTP layer's weights +0.45 GB, KDA slots 17 -> 49 +0.59 GB, the MTP layer's DSA caches +0.25 GB), which is about
  the base's whole headroom at an 8192-row prefill (scratchpad 1.81 GiB + the in-flight prefill outputs). The probe
  held no extra graphs that the service does not (the service warms prefill, spec and the plain determinism shapes in
  one process too), so the service would have hit it in its first prefill.
- **Fix: KDA_RING 2** (`engine/config.py`): a request slot owns 2 KDA slots (33 instead of 49, -0.30 GB per rank). The
  verify reads kall[j], stores row 0's post-row state (the rejected-draft snapshot) into kall[1 - j] and row 1's
  back into kall[j] IN PLACE (the pair kernel reads its input once before any store, as the served in-place kernel
  does; padded pairs already aliased scratch slot 0). The rotation is the same rule mod 2: next j = (j + 1 + a) % 2,
  kout = (kall[(j + 1) % 2], kall[(j + 2) % 2]). Self-test kda_pair now checks the in-place store (B 16 / 32 bitwise
  vs two served steps on all ranks, j17).
- **j17 (ad6cfba0, one replica, one process group per arm).** spec arm (self-test, timing, e2e vgreedy / real / real2
  / syn on 64 real-text 6.6-8.1k-token prompts x 64 tokens, prefill + spec graphs in one process): no OOM; free HBM
  (allocate-until-refused after `runtime.release_cached`) 0.89-1.00 GiB per rank. spec32 sync 56.41 / 56.53 ms,
  pipelined 51.21 / 51.16 ms (real / synthetic); e2e iteration p50 ~54 ms in every mode. Real AL 1.8475 (both runs),
  syn 1.8188 (64-token requests: truncation). real == real2 64 / 64, ranks agree; real vs vgreedy 39 / 64 equal,
  vgreedy vs plain 32 / 64, real vs plain 33 / 64 (batch-composition numerics: the 32-row verify batch vs the 16-row
  plain step route experts / copies differently; the real path diverges from vgreedy no more than vgreedy from plain).
- **j18 (4070e49b, the service, syn launch): exit 67**, replica 1 rank 27's startup self-test moe_prefill_m32768_router
  could not load its NEFF (NRT_RESOURCE in nrt_load_util, collectives / scratchpad allocation) after the M 16384
  cases; the real launch's self-tests passed on every rank. The pre-warm-up self-tests are the service's tightest HBM
  point: the M 32768 MoE cases hold ~0.8 GiB of operands while their NEFF grows the shared scratchpad to ~1.76 GiB.
- **Fix: the request caches after the self-tests.** `Engine(defer_pools=True)` (the service's `build_engine`) and
  `Engine.alloc_pools()` after `selftest.run_engine`: the pre-warm-up self-tests never touch the engine's pools (only
  the determinism cases after warm-up do), so they now run with the pools' 3.6 GB (+ the MTP caches) still free.
  Plus `runtime.release_cached` (gc + the caching allocator's emptyCache) before every self-test case, each first-pass
  warm-up shape and the determinism cases, and after the self-tests / warm-up: a NEFF load's runtime allocation
  cannot drain the allocator's cached segments itself.
- **j18 real launch: exit 4**, every self-test passed, then the warm-up's SECOND-pass 8192-row prefill (after all 18
  spec + decode shapes loaded) hit nrt_tensor_allocate status 4 on replica 0: the OOM table (rank 10) shows 23.77 GiB
  in use, tensors 21.13 GiB (persistent 20.47 + 0.66 prefill transients), shared scratchpad 1.81, and 97 NEFFs'
  code / constants / runtime / collective rings ~0.83 GiB (j16, before the spec warm-up: ~0.27). The prefill transient
  needs more than the ~0.8 GiB the full service NEFF set leaves.
- **Fix (with the deferred pools): fewer spec shapes, a shorter prefill queue.** `SPEC_CONTEXT_BUCKETS` (7680, 8704,
  9216): the verify iteration's own context ladder (`EngineConfig.spec_buckets`; prefill and plain decode keep the
  full ladder), 6 spec shapes instead of 18 (a shorter context reads the 7680 bucket, masked as in every bucket).
  `engine.PREFILL_LAG` 4 (was the shared 12): a prefill step keeps at most 4 launches queued, each holding its outputs
  (attention region ~40 MiB, FFN region 16 MiB per rank at 8192 rows; a region runs ~13 ms on average).
- **j19 (c3eb9c5f, the service, both replicas, 128 concurrent real-text 6.6-8.1k-token prompts x 512 tokens, 2 passes
  per launch).** Every launch ready (54 self-test cases + determinism incl. determinism_spec on every rank; cap probe
  spec_32 57.3-58.3 ms -> row cap 16, bench_concurrency 128). syn: /state.spec AL 1.8562 / 1.8566 per pass (-0.2%),
  iteration (decode_step_ms) 54.6 ms, TPOT p50 29.5 ms, TTFT p50 20.7-20.9 s (all 128 at once). real: AL 1.906 /
  1.904, iteration p50 52.9 ms (mean 48.4-48.7 incl. 16-row tails), TPOT p50 27.0-28.3 ms. vgreedy (synthetic AL
  1.0): TPOT 52.7-54.7 ms. Texts pass 0 vs pass 1 (the requests land in other groups / slots / batches): syn 0, real
  1, vgreedy 0 of 128 equal, real vs vgreedy 3 / 128 (first divergence from the first token for a few requests):
  the plain verify-path greedy (vgreedy, no acceptance) is as batch-composition-sensitive as real, so the divergence
  is batch numerics, not acceptance (j17: same composition -> real == real2 bitwise, ranks agree). Probe warm arm
  (the service's own warm-up on one replica, then a real wave): free HBM 0.94-1.06 GiB per rank with every service
  warm-up shape loaded, unchanged after the wave.
- **Device memory reporting.** Neither the driver's sysfs device_mem counters (j17) nor the caching allocator's
  `_get_memory_stats` (0 in the j18 service) show the ranks' tensors under this runtime (NEURON_RT_MAP_HBM); the
  reliable number is the probe's allocate-until-refused free HBM (j17: 0.89-1.00 GiB per rank idle, every graph
  loaded) and the OOM dump's table (j16).

## c64-mtp plan 1 (task glm-8k1k-c64-mtp, 2026-11-26): the C64 MTP k = 1 service, block-scaled M 64

- **What runs.** b023585e's MTP k = 1 service (its diff from 2b23ccb0) on plan 27's profiles, `--profile C64`: 8
  requests = 16 verify rows per DP group (`Profile.spec_rows` (16,)), so the routed MoE runs M 64 on the served
  block-scaled kernel (`moe.PER_CHANNEL` False: the c64-mtp contract has no i15-gpu precision allowance) and the DSA
  pooled keys / decode indexer stay fp32 (`dsa.PK_BF16` False). With MTP a group's request slots stop at the spec
  bucket's pair count (pair i = slot i + 1; a reused slot 9 overflowed the 8-pair bucket in the CPU stub). Slots stay
  17 per group (pool shapes as before), so HBM is the C 128 service's less the fewer spec shapes.
- **j3 (205c3975, --gpus 64, scripts/c64mtp_p1_job1.sh).** real service (check launch env): ready 1150 s (cold
  compiles), every self-test (50 cases + determinism_prefill / decode_b8 / pipeline / spec) passed on both replicas;
  the protected check's request sequence in its order (oracle, chat, invalid, disconnect, isolation) all PASS,
  incl. the 8-prompt passkey isolation (concurrent and one at a time: every key retrieved); real AL over the check
  1.63, over a 64 x 256-token real-text wave 1.875 (iteration p50 41.9 / 42.4 ms per replica, TPOT p50 22.5 ms).
  synthetic service: ready 490 s; 2 passes x 64 x 512 tokens: AL 1.8561 / 1.8565 (-0.2%), iteration p50 42.65 ms,
  TPOT p50 23.0 ms, TTFT p50 10.4 s, prefill step 1278 ms (8192 rows per group). Engine probe (one replica, ctx 8704,
  scratch slot, full width): spec16 sync 41.5 / pipelined 36.0 (real) / 35.4 (synthetic) ms, plain decode8 sync 31.3 /
  pipelined 26.0 ms; e2e iteration p50 42.5 ms (real-text prompts, real slots) in every mode; real == real2 32/32,
  ranks agree; real vs vgreedy 10/32 (batch-composition numerics, as j17). Free HBM (allocate until refused) with
  every C64 service warm-up shape loaded 0.89-1.05 GiB per rank, unchanged after a real wave.
- **Reading.** The service iteration (42.6 ms) is ~6.6 ms above the probe's scratch-slot pipelined number, as the
  plain step is (service R8 32.1 vs probe 26.0): the probe understates real-slot / real-routing steps.

## c32-mtp plan 1 (task glm-8k1k-c32-mtp, 2026-11-26): the C32 MTP k = 1 service, 8 verify rows per group

- **What runs.** The c64-mtp plan 1 port (101ac64d..0e263765: b023585e's MTP k = 1 service, block-scaled MoE,
  `moe.PER_CHANNEL` / `dsa.PK_BF16` False) with `--profile C32` serving its own spec bucket: `Profile.spec_rows` (8,)
  = 4 requests x 2 rows per DP group (routed MoE M 32), not padded to 16; the KDA pair kernel at B 8 gets its own
  startup self-test case (`kda_pair_b8`). The scheduler's slot cap (4 + scratch) follows from the bucket.
- **j5 (b86021fe, --gpus 64, scripts/c32mtp_p1_job1.sh).** real service (check env): ready 1110 s, all 50 self-test
  cases + determinism_prefill / decode_b8 / pipeline / spec pass on both replicas; the check's request sequence in
  its order (oracle, chat, invalid, disconnect, isolation) all PASS, incl. the 8-prompt passkey isolation (concurrent
  and one at a time: every key, 19494 included); real AL over the check 1.63, over a 32 x 256-token real-text wave
  1.894; spec iteration p50 34.15 / 34.65 ms per replica, TPOT p50 18.1 ms. synthetic service: ready 480 s; 2 passes
  x 32 x 512 tokens: AL 1.8559 / 1.8576 (-0.2% / -0.1%), iteration p50 34.65-34.75 ms, TPOT p50 18.8 ms, TTFT p50
  5.2 s, prefill step 1272 ms (4 x 2048 rows per group). Engine probe (one replica, ctx 8704, scratch slot): spec8
  sync 33.2 / pipelined 29.2 (real) / 28.2 (synthetic) ms, plain decode8 sync 31.25 / pipelined 26.96 ms, ONE MTP
  draft pass (`spec_mtp` region alone, 8 rows per group) 2.47 ms p50; e2e iteration p50 34.4 ms in every mode; real ==
  real2 16/16, ranks agree; real vs vgreedy 10/16 (batch-composition numerics, as C64 j3). Free HBM (allocate until
  refused) 1.00-1.125 GiB with prefill + spec graphs, 0.906-1.062 GiB with every C32 warm-up shape loaded,
  unchanged after a real wave.
- **Reading.** Iteration 34.7 ms (kill line 41) = the plain C32 R4 step (~29.3 modelled) + ~5.4 ms. Wave model (per
  replica: 4 prefill steps x 1.27 s + 1005 / 1.86 x 1.007 = 544 iterations x 34.7 ms = 18.9 s, x 1.013) ~24.3 s ->
  ~684 tok/s/chip at ~53 tok/s/user (TPOT 18.8 ms), +46% over the modelled 467 base. k = 3 projection: the C64
  16-row spec service iteration (42.6 ms, one draft pass) + 2 chained draft passes (~2.5 ms each) ~ 47.6 ms (drop
  line 50) -> 338 iterations -> ~16.1 s + 5.1 s -> ~766 tok/s/chip; stage 2 (branch plan-1-stage2) builds it.

## c32r1 plan 2 (task glm-8k1k-c32-mtp-r1, 2026-11-27): C32 MTP k = 3 on the c16-mtp-r1 k-generic path

- **What runs.** The c16-mtp-r1 k = 3 path (632c484a + 5eb50b7b: c8-mtp plan 1's k-generic spec, quad KDA chain kernel,
  chained drafts, device prefix acceptance, KDA ring slots after the request slots) with `--profile C32`: 4 requests x
  4 verify rows = 16 rows per DP group (routed MoE M 64, block-scaled), `dsa.PK_BF16` True (operator ruling
  2026-11-27). Arm b below ran the 16-row quad call as two 8-row calls (`kda.QUAD_SPLIT` 8, since removed).
- **Why not the b1904684 port.** Its k = 3 iteration faulted with nrta status=1006 (vector-DGE out-of-bound access,
  `dsa.py` cache_write scatter, odd physical cores, rank-dependent) in every device-fed iteration and in its chained
  draft passes (j3 / j4 command probes, check j5 of 4ee21ab9), also with the chained passes on a compact 8-row block.
- **j6 (95bd6376, scripts/c32r1_oob_job.sh).** On this path both arms run clean: host-fed + 2 device-fed iterations
  at ctx 9216 / 8704 x 3 salts, synced per region with every staged index tensor read back and compared (no
  corruption), then async and the service warm-up. Arm a (one 16-row quad call): pipelined spec pair 86.8 ms, async 3
  iterations ~125 ms; arm b (two 8-row calls): 93.7 / ~138 ms. Served: arm a (one call).

## Cross-core CoreBarrier before the write (glm-agentx-uc-c64 plan 14, 2026-12-24, neuronx-cc of SDK 2.33)

- **Symptom (j25).** The k 2 decode pool's draft region reported "scatter/gather ... out-of-bound access" at `dsa.py`
  arena_writes_cp's latent scatter from its first warm-up on, only on odd physical cores, on 31 of 32 ranks, not at every
  launch. The runtime does not fail the launch; a later chain ended in nrta 1006.
- **Cause.** The graph's indices are right (tests/test_arena_write_bounds.py, k 1 to 3). The chained pass's positions and
  arena bases are read by both cores and by the site's NKI kernel, so the compiler keeps them in shared HBM: core 0
  writes, a CoreBarrier, core 1 reads. In 7 of the 8 buckets (not 131,072) the front end emitted that barrier before
  core 0's write (already in bir.json, before the back end), so core 1 used whatever was there. A stale value that is in
  range gives no report: it writes another row or page of the MTP layer's arena.
- **Fix.** `spec_vp.rows3`: the same values by concatenation, not a select. A product with the mask column, or the select
  moved ahead of pass 1, compiled to the same wrong order.
- **Check.** `bench/barrier_scan.py`, run by bench/block_gate.py on every module (loop bodies and exact elements since
  its second version). Nothing at start-up sees this: the self-test runs kernels, not this region. Any new region that
  computes an index and uses it on both cores needs the gate.
