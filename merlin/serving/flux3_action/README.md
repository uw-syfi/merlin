# FLUX 3 Action DROID (`merlin/serving/flux3_action`)

End-to-end serving of Black Forest Labs' **FLUX 3 Action** world action model (7B DiT, released
`black-forest-labs/flux-3-action-droid` base BF16 policy) on **one Trainium2 logical NeuronCore**, with real
weights, the OpenPI / RoboLab websocket protocol BFL's `serve-robolab` speaks, and a three-layer
robot-serving benchmark replayed from real DROID episodes.

| | |
|---|---|
| Request (cached prompt), 1 core, p50 | **2030 ms** (DiT 1917 + VAE 105 + host 8) |
| Request (cached prompt), 4 cores tensor-parallel (`FLUX3_TP=4`), p50 | **755 ms** (DiT 642 + VAE 105 + host 5) |
| DiT step alone (MegaBench grade, synthetic weights) | 1748.8 ms (5.60x vs eager PyTorch on the same core) |
| Accuracy vs BFL reference (FP32 DiT), 3 real DROID observations | actions rel. 0.0032-0.0076 (BFL's own BF16: 0.0027-0.0070), joints <= 0.023 rad |
| One robot, 15 Hz, BFL default (execute chunk, then infer) | robot moving **50.6 %** of the time |
| One chip (4 replicas), saturated | ~1.4 chunks/s |

## Stack

```
client (robot)  --msgpack/websocket-->  engine/server.py  (FIFO, one request on the engine at a time)
   observation: 540x640 uint8 composite (or 3 DROID views), 7 joints + gripper, prompt
engine/engine.py, per request on one logical NeuronCore (24 GB):
   host_pre   composite -> reflect-padded 544x736 canvas in [-1, 1]; gripper flip; noise from the seed (BFL order)
   text       Qwen3-VL-4B contexts (8 layers x 2560) of the caption and of "" (CFG null), cached per caption (CPU)
   vae_encode single-frame KinoVAE encoder (engine/vae.py), torch.compile(backend="neuron")
   dit        ONE NKI megakernel call: 4 Cosmos-UniPC steps x 2 CFG passes, 5 mode blocks/stream + 28 joint blocks
   host_post  actions / action_scale, gripper flip back -> float32 (32, 8)
```

- `megakernel/`: the NKI megakernel (MegaBench case `wam-chunk-step-flux3-action-7b-droid-trn2-nc1`, written by a
  VibeSys campaign), `submission.py` (`build(case) -> run(inputs)`), `case.json`, `TASK.md`, the vendored task
  reference it builds its constants from.
- `engine/weights.py`: released checkpoint -> the kernel's stacked layout (no transformation of values).
- `engine/vae.py`: the VAE encoder in plain PyTorch. **Single frame is exact**: BFL's reference repeats the frame
  into a 45-frame clip and keeps latent 0, but the encoder is causal in time (temporal neighborhood attention looks
  back only; both `TemporalMerging` layers pair frame 0 with itself), so latent 0 depends on frame 0 alone
  (checked: 3e-7 relative in FP32; BFL's own serving path also sets `single_frame_encode = True`).
  Neighborhood attention (5x5, NATTEN's inward-shifted borders) is written as banded dense attention under a
  static mask, so neuronx-cc compiles it (the gather form did not finish compiling in 20 min).
- `engine/text.py`, `engine/server.py`: BFL `Qwen3VLEmbedder` semantics; OpenPI msgpack-numpy protocol, with
  `server_timing` = BFL's `infer_ms` plus `queue_ms` and the per-stage split.

### Two changes the real weights needed

1. **Softmax offset cap (correctness).** The kernel subtracts a static bound
   `B = sqrt(hd) * max|q_norm| * max|k_norm|` instead of the row max. On the released weights joint layer 23 has
   `B = 194` against real scores <= 33, so every `exp(s - B)` underflows and the
   softmax is 0/0 = NaN. `megakernel/flux3_block.py` caps `B` at 64 (overflow would need a score > 152; the real
   maxima are 2-38; the synthetic grading weights have `B ~ 11`, so the graded kernel is unchanged).
2. **Joint transposed stack 28 -> 20 layers (`FLUX3_JSTACK`).** The DiT-only kernel fills the 24 GB core
   (13.8 GB weights + 7.6 GB private transposed stacks); with the VAE encoder resident the kernel fails to load.
   20 layers: DiT 1917 ms in serving (24 layers: 1907 ms). Most of the gap to the graded 1749 ms is not explained
   by this knob and is still open.

## Tensor parallelism over one chip (`FLUX3_TP=4`)

`FLUX3_TP=4` (or `server.py --tp 4`, with `CORE=0-3`) runs one request's DiT on all four logical cores of the
chip, in the same single megakernel launch per core. The engine process is rank 0 (host stages, text encoder,
VAE, DiT rank 0); `engine/tp.py` starts ranks 1-3 as worker processes that keep only their weight slices (heads
and MLP features split four ways: 4.0 GB per core instead of 14 GB). In every DiT block each rank computes its
heads and MLP features, then the out-projection partials are summed over the ranks with one NKI SBUF
all-reduce per 512-token chunk (bf16, overlapped with the next chunk's matmuls) before the gated residual, so
the token state stays replicated. Everything else (embeddings, adaLN, final layers, CFG, UniPC) runs
replicated. Default `FLUX3_TP=1` is unchanged.

| trn2.3xlarge | 1 core | TP4 |
|---|---|---|
| DiT step, synthetic weights (MegaBench case) | 1748.6 ms | **632.3 ms** (2.77x) |
| DiT, real weights, in the server (p50) | 1916.6 ms | **641.6 ms** |
| request, cached prompt, client p50 / p99 (30 after a pass over all 27 captions) | 2030 / 2377 ms | **754.8 / 757.1 ms** |
| actions rel. error vs BFL FP32 DiT, 3 DROID observations | 0.0032-0.0076 | 0.0032-0.0068 (BFL BF16: 0.0027-0.0070) |
| MegaBench FP32 oracle band, full case (actions / video rel.) | pass | pass: 0.0075 / 0.0240 (BF16 ref 0.0087 / 0.0258) |

Where the TP4 time goes (fit of steps x joint depth, synthetic weights): a joint layer (both CFG passes) costs
4.90 ms vs 13.67 ms on one core (2.79x of an ideal 4x), the rest of a step 14.9 vs 36.9 ms, the per-call fixed
part 23.5 vs 70 ms. The joint-block overhead over an ideal 4x split is the bf16 all-reduce (~50 ms per call;
113 ms in FP32) and the LayerNorm, which every core still runs on all tokens (~58 ms). Measured dead ends:
larger all-reduce buffers (slower, or rejected by the runtime above ~24 KiB per partition) and splitting the
LayerNorm between a core's two programs through HBM (+59 ms).

**Same chip, measured:** vLLM Omni Neuron 0.32.0.0.3.0 (DLC `pytorch-inference-vllm-omni-neuronx`, SDK 2.34) with
its own one-chip config `flux3_action_base_tp4.yaml` (only the weight paths made local), driven by the same
`bench.py seq` run (27-caption warm-up, 30 timed requests): **1367.0 ms** client p50 (p90 1368.0), vs **754.8 ms**
here, 1.81x faster. Its actions vs BFL's FP32 DiT on the 3 parity observations: rel. 0.0035-0.0109 (this stack
0.0032-0.0068), so both do the same work. vLLM Omni publishes no one-chip number; its 0.394 s is 8 logical cores on 2
chips (TP4 x CFG2), against which this stack is 1.9x slower on half the cores. Even a perfect 4x split of the single-core kernel would be ~440 ms of DiT + 105 ms VAE, so matching it on
one chip needs less DiT work (the `gd` / `sd` variants, or lower-precision matmuls), not only better scaling.

## Results (trn2.3xlarge, real weights, real DROID traces)

"Modelled" rows put a published latency through the identical client harness (`--fake-latency-ms`, FIFO stub
server): they are not measurements of a GPU.

### Layer 1: sequential microbenchmark (1 core, 60 requests after 10 warm-up)

| | p50 | p90 | p99 |
|---|---|---|---|
| client round trip | 2030.3 ms | 2369.3 | 2376.7 |
| server | 2027.0 | 2366.1 | 2373.4 |
| - dit | 1916.6 | 1916.8 | 1916.9 |
| - vae_encode | 105.0 | 105.2 | 105.3 |
| - host_pre / host_post | 4.2 / 0.7 | | |
| - text, cached / first use of a caption | 0 / 337 ms | | |

p90+ is the first request of each episode's caption (text encoder on the host CPU). Server start: weights
10 s, warm-up incl. neuronx-cc and NKI compile ~410 s (with a warm compile cache: the NKI trace only).

### vs other FLUX 3 Action serving engines (published numbers, base BF16 unless noted, one request at a time)

| engine | hardware | latency / request (p50) | source |
|---|---|---|---|
| **this stack** (single-launch NKI megakernel, 1 replica per core) | **Trainium2, 1 logical core** | **2.03 s** (client) | measured, 60 real DROID requests after 10 warm-up |
| vLLM Omni + Neuron plugin 0.32.0.0.3.0 (Neuron SDK 2.34) | Trainium2, 8 logical cores (2 chips), TP4 x CFG2 | 0.394 s client / 0.388 s forward | [Neuron model card][omni] |
| same, `gd` (guidance-distilled) | Trainium2, 8 cores, TP4 x CP2 | 0.252 s / 0.246 s | [Neuron model card][omni] |
| same, `sd` (step-distilled, 1 step) | Trainium2, 8 cores, TP4 x CP2 | 0.083 s / 0.078 s | [Neuron model card][omni] |
| SGLang-Neuron 0.1.0 (preview) | Trainium2, TP4 x CFG2 (8 cores) | not published (accuracy gates only) | [recipe][sgln] |
| SGLang (diffusion runtime), eager | 1x H200 | 0.41 s (`gd` 0.24, `sd` 0.09) | [SGLang cookbook][sgl] (median `infer_ms`, 50 sequential after 10 warm-up) |
| SGLang, eager / CUDA graphs | 1x RTX 5090 | 1.14 s / 1.125 s | SGLang cookbook, sglang PR #42171 |
| BFL `flux-action`, compiled + optimized | B200 (inferred) | 0.246 s (FP8: 0.182 s) | bfl.ai model page |

[omni]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-omni-neuron/docs/models/flux3-action.html
[sgln]: https://github.com/sgl-project/sglang-neuron/blob/main/docs/model-recipes/flux3-action.md
[sgl]: https://docs.sglang.io/cookbook/diffusion/FLUX/FLUX-3-Action

Hardware-normalized: vLLM Omni spends 0.394 s x 8 cores = 3.2 core-seconds per chunk, this stack 2.03 (2.53 under
full-chip load); per chip that is ~1.27 vs ~1.4 chunks/s. The two are at parity on throughput per core, but vLLM
Omni's latency is 5x lower because it spreads one request over 8 cores, which is what real-time control needs.
(The vLLM Omni numbers are from a `trn2.48xlarge`, which its card says varies by 10 % or more between nodes; this
stack ran on a `trn2.3xlarge`. Not yet compared on the same node.)

#### Gaps vs the vLLM Omni Neuron implementation

| | vLLM Omni Neuron | this stack |
|---|---|---|
| parallelism per request | TP4, TP4 x CP2 (ring attention), TP4 x CFG2, TP8 x CP2 (4-16 cores) | 1 core per request (data-parallel replicas), or TP4 over one chip's 4 cores (`FLUX3_TP=4`) |
| variants | `base`, `gd`, `sd` | `base` only |
| text encoder | Qwen3-VL language model on Neuron (NKI), one compiled graph per 80-token bucket | Qwen3-VL on host CPU, cached per caption (337 ms on a cache miss) |
| DiT | NKI block kernels in compiled graphs | one NKI megakernel launch for all 4 steps x 2 CFG passes |
| VAE encoder | single frame, tiled neighborhood attention, one Neuron graph | same idea (banded masked attention, `torch.compile`), 105 ms |
| serving | vLLM Omni engine, OpenPI WebSocket `/v1/realtime/robot/openpi` + deploy configs, `max_num_seqs: 1` | standalone OpenPI server, FIFO, one engine per core |
| accuracy gate | 16 DROID observations vs FP32 and BF16 CPU references (`assert_close_three_way`), all 7 configs | 3 real DROID observations vs BFL's own pipeline (BF16 and FP32 DiT), stage by stage |
| benchmark | sequential plan latency (p50/p90) only | sequential + closed-loop 15 Hz (sync/async) + fleet sweep with per-stage split |

Benchmark traces: vLLM Omni's card measures "after a pass over 16 DROID observations and 10 warm-up plans, 50 timed
plans" (client = `Omni.generate` wall time, forward = observation preparation to actions on host), but does not
publish which DROID observations, prompts or seeds, and the repo (`aws-neuron/vllm-omni-neuron` @ `830e5b7`) has no
benchmark script; its tutorial's client times 60 plans (10 warm-up) of one synthetic observation (three black
360x640 views, zero state, "put the marker in the cup", seed 0) including WebSocket transport. SGLang's
`bench_flux3_action` likewise sends synthetic 360x640 uint8 views. This stack replays 27 real Cosmos3-DROID episodes
(pinned revision, `bench/fetch_droid.sh`) with their own captions and states, at 15 Hz.

### Layer 2: one robot in closed loop at 15 Hz (fraction of ticks the robot moves)

| latency | sync (BFL `select_action`: run 32, then infer) | async (infer while executing, drop stale) |
|---|---|---|
| **2030 ms, Trainium2 (measured)** | **50.6 %** (14 pauses/min) | **3.2 %** (31 of 32 actions stale on arrival) |
| 1140 ms, RTX 5090 (modelled) | 64.0 % | 76.2 % |
| 410 ms, H200 (modelled) | 81.8 % | 99.2 % (all chunks on time) |
| 246 ms, B200 (modelled) | 88.9 % | 99.6 % |

Async can keep a robot moving only if latency < 16 ticks (1.07 s): a chunk of 32 must still hold more fresh actions
than the ticks the next request takes. The released checkpoint has `rtc_max_prefix = 0`, so RTC inpainting of the
committed prefix is not available.

### Layer 3: fleet (robots in sync mode, random phase, one episode each)

| robots | Trainium2, 4 replicas (1 per logical core), measured | H200, 1 GPU, modelled |
|---|---|---|
| 1 | 50.1 % moving, rtt 2.03 s | 81.8 % |
| 4 | 47.5 %, rtt 2.26 s, 0.90 chunks/s | 81.7 %, 1.53 chunks/s |
| 8 | 37.4 %, rtt 3.37 s, 1.42 chunks/s (saturated) | |
| 16 | 17.8 %, rtt 9.5 s, 1.33 chunks/s | |

With all four logical cores busy the DiT slows from 1917 to 2530 ms (+32 %; VAE unchanged): the replicas contend
for a shared chip resource (presumably HBM bandwidth; not yet profiled). A single-core benchmark therefore
overstates chip throughput by ~1/3. In async mode a modelled H200 keeps 3 robots at 97 % and collapses at 4.

## Benchmark method (`bench/bench.py`)

Robot serving is benchmarked as closed-loop control, not as Poisson request streams. The suite follows what
VLA serving stacks publish:

1. **`seq`**: SGLang / OpenPI-style microbenchmark. One request in flight, warm-up excluded, p50 / p90 / p99 of
   client round trip and server time with the stage split; cold-prompt requests reported separately.
2. **`loop`**: real-time control as in the RTC and BFL serving docs: a robot at 15 Hz executes one action per tick
   from a 32-action chunk (action k targets tick t0 + k + 1). `sync` is BFL's default `select_action`; `async` is
   LeRobot async inference (request at `trigger = ceil(latency / tick) + 1` actions left, drop actions whose tick
   passed). Metrics: moving fraction, stall events per minute, delay in ticks, on-time fraction, chunks/s.
3. **`fleet`**: LeRobot-async / multi-robot serving style: N robots with random phases, each replaying its own
   episode, robot i on replica i mod M; sweep N until saturation.

**Trace:** 27 real episodes of NVIDIA `Cosmos3-DROID` (success split, chunk 0, the public DROID sample BFL's docs
use, pinned revision `5c11a20a`), decoded at 15 Hz into exactly what the RoboLab client sends: the 540x640
composite (wrist on top, exteriors at half resolution), joint positions, gripper, and the episode caption.
The replay advances with the robot (frame index = actions executed), so a stalled robot sends the same frame.

**Correctness (`bench/golden.py`, `bench/parity.py`):** BFL's `flux-action` code (`FluxActionPolicy
.predict_from_composite`, CPU, NATTEN replaced by a brute-force stand-in in `bench/natten_stub`) produces golden
outputs on real observations with the DiT in BF16 and in FP32; the engine is compared stage by stage (text context:
exact; VAE latent: 1.0-1.2 % vs BF16 CPU, inside the BF16 noise; actions: as BF16 BFL vs FP32).

## Run

```bash
# 1. weights (gated: accept the license on both HF repos first; ~25 GB)
HF_TOKEN_FILE=~/.hf-token merlin/serving/flux3_action/bench/fetch_weights.sh $FLUX3_WEIGHTS
# 2. image
docker build -t flux3-serve:1 merlin/serving/flux3_action/docker
# 3. traces: public Cosmos3-DROID sample (~760 MB) -> 27 episodes of RoboLab requests (~14 GB)
merlin/serving/flux3_action/bench/fetch_droid.sh $DROID_DIR
python -I merlin/serving/flux3_action/bench/prepare_traces.py $DROID_DIR $FLUX3_TRACES . 27   # needs av, pyarrow
# 4. parity (after bench/golden.py produced $FLUX3_RESULTS/parity/golden_*.npz)
merlin/serving/flux3_action/docker/run.sh python -I merlin/serving/flux3_action/bench/parity.py
# 5. serve + benchmark
merlin/serving/flux3_action/docker/start_servers.sh 4
python -I merlin/serving/flux3_action/bench/bench.py seq   --traces $FLUX3_TRACES
python -I merlin/serving/flux3_action/bench/bench.py loop  --traces $FLUX3_TRACES --mode sync --seconds 180
python -I merlin/serving/flux3_action/bench/bench.py fleet --traces $FLUX3_TRACES --mode sync --robots 1,4,8,12,16 \
    --servers ws://127.0.0.1:8000,ws://127.0.0.1:8001,ws://127.0.0.1:8002,ws://127.0.0.1:8003
merlin/serving/flux3_action/docker/stop_servers.sh
```

CPU tests: `pytest -q merlin/serving/flux3_action/tests`.

## Next

1. DiT latency decides whether async control is possible at all (< 1.07 s): TP across the 4 logical cores
   (MegaBench has a `-trn2-tp4` variant; vLLM Omni reaches 0.394 s with TP4 x CFG2 on 8) and the `gd` / `sd`
   variants. Then compare against vLLM Omni on the same node and the same real-trace benchmark.
2. Profile the 4-replica slowdown (+32 % DiT).
3. VAE: neighborhood attention costs ~10x the block's matmuls (a fused NKI kernel would make it ~10-20 ms).
