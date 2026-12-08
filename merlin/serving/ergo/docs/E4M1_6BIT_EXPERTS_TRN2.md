# 6-bit Per-Channel E4M1 Experts on Trainium2 (Issue #46)

Can routed expert weights (`H=8192, I=4096`) be stored below 8 bits/weight and dequantized on the fly on
Trainium2 without breaking the decode MoE latency budget (~120-130 us/expert) or prefill budget?

**Yes — at 6 bits/weight (`E4M1`, the top 6 bits of `FP8 E4M3`).** While native 4-bit MXFP4 hits a hard VectorE
floor (`~298 us/expert` even with 4-op `FP8 E4M3` unpack + ScalarE cast + BF16 scale multiply; `~376-395 us` in
PR #71's BF16-subnormal path), **6-bit per-channel `E4M1` lands at 121-123 us/expert in decode (beating FP8 by
4.3% at `R=32`) and 154 us/expert in prefill (+0.9% vs FP8)**, while freeing **+3.94 GiB/core (+252 GiB across
a 16-chip `trn2.48xlarge`)** — nearly tripling Ergo's global KV cache pool.

Code:
- Packing / inverse / reference: `merlin/serving/ergo/neuron/ops/moe_e4m1_layout.py`
- LNC=2 NKI kernels: `merlin/serving/ergo/neuron/ops/moe_e4m1_probe_nki.py`
- Bench & tests: `merlin/serving/ergo/sim/kernel_bench.py` (`--op moe_e4m1_probe`),
  `merlin/serving/ergo/neuron/tests/test_moe_e4m1.py`

## 1. Format & 4-Engine Pipeline

Ergo converts native MXFP4 (`E2M1 + E8M0`, block 32) to per-channel `FP8 E4M3` with power-of-two scales
(`merlin/serving/ergo/weights/mxfp4.py`, `shift=5`). Because `E2M1` has only 1 mantissa bit:
- Every weight in a block with per-channel exponent spread `d = g - e <= 11` (a `24,576x` dynamic range within
  every output channel) has **`bits [1:0] == 00`** in its `FP8 E4M3` byte (all normal E4M3 values plus the
  first subnormal tier `2^-7`).
- Dropping the 2 redundant LSBs packs 4 matmul column chunks (`CW=512` bytes = `128 uint32` words each, total
  `2048` columns) into 3 `int32` words (`16` FP8 weights per `3 int32` = `6 bits/weight`, `48 MiB/expert` vs
  `64 MiB` FP8):
  ```text
  w0 = c0 | ((c3 >> 6) & 0x03030303)
  w1 = c1 | ((c3 >> 4) & 0x03030303)
  w2 = c2 | ((c3 >> 2) & 0x03030303)
  ```
- Unpacking on VectorE takes **8 `int32` ops per 16 weights (`0.50` ops/weight, ~101-102 us/expert)** with
  zero cross-lane shuffles, writing directly to the 4 `CW=512` TensorE moving operands.
- Because weights stay in per-channel `FP8 E4M3` (no per-block scale multiply on VectorE), evacuating all
  non-unpack ops (`xT`/`y_sb` copies, `relu`, `square`, `up_scale^2` multiply) onto ScalarE and using
  output-chunk column tiling (`ctc`) leaves VectorE dedicated exclusively to the 6-bit unpack, which hides
  completely beneath DMA (~100-118 us) and TensorE (~90-142 us).

## 2. Real-Silicon Measurements (`trn2.3xlarge`, LNC=2, `H=8192, I=4096`)

Per-expert kernel time in `us` (device-timed `(t_8items - t_1item) / 7` slope, `nrtpy` `mode="device"`).
`fp8_v2` is the matched 8-bit FP8 control (`ctc`, ScalarE evacuations, no per-item `ds` — matching production
`moe_ep_decode(finish=False)`). The 4-core rows run 4 independent LNC=2 processes simultaneously across all 4
logical cores (`cores 0-3`) of the chip.

| Variant | Weight HBM | Load | `R=1` | `R=4` | `R=8` | `R=32` | `R=128` (Prefill) |
|---|---:|---|---:|---:|---:|---:|---:|
| `fp8_v2` (8-bit control) | 64 MiB | 1 core | **118.3 us** | **120.8 us** | **120.9 us** | 126.4 us | **152.8 us** |
| `e4m1_v2` (`nk=8, interleave_c`) | 48 MiB | 1 core | 122.0 us (+3.1%) | 123.2 us (+2.0%) | 121.8 us (+0.7%) | **121.0 us (-4.3%)** | 160.5 us (+5.0%) |
| `e4m1_v2` (`nk=4, interleave_c`) | 48 MiB | 1 core | 123.2 us (+4.1%) | 124.2 us (+2.8%) | 124.7 us (+3.1%) | 127.5 us (+0.9%) | 157.2 us (+2.9%) |
| `e4m1_v3` (`nk=4, prefetch`) | 48 MiB | 1 core | 124.9 us (+5.6%) | 126.1 us (+4.4%) | 126.4 us (+4.5%) | 129.1 us (+2.1%) | **154.2 us (+0.9%)** |
| `fp8_v2` (8-bit control) | 64 MiB | **4 cores** | **118.4 us** | **120.0 us** | **121.1 us** | 126.1 us | **153.0 us** |
| `e4m1_v2` (`nk=8, interleave_c`) | 48 MiB | **4 cores** | 121.8 us (+2.9%) | 123.0 us (+2.5%) | 121.7 us (+0.5%) | **120.9 us (-4.1%)** | 160.6 us (+5.0%) |
| `e4m1_v2` (`nk=4, interleave_c`) | 48 MiB | **4 cores** | 123.2 us (+4.1%) | 124.3 us (+3.6%) | 124.7 us (+3.0%) | 127.7 us (+1.3%) | 157.1 us (+2.7%) |

*(For comparison, on the same hardware and harness: PR #71's 4-bit BF16-subnormal path measures `377.4 us`, and
the fastest exact 4-bit path using 4-op `FP8 E4M3` unpack + ScalarE FP8->BF16 cast + VectorE BF16 scale multiply
measures `297.7 us`, still limited by `118 us + 167 us = 285 us` of VectorE work.)*

### `neuron-explorer` Engine Utilization (`n_items=8`, LNC=2 core 0, per-expert averages)

| Kernel (`n_items=8`) | Total / exp | HBM Read (8 exp) | DMA active | VectorE active | ScalarE active | TensorE active |
|---|---:|---:|---:|---:|---:|---:|
| `fp8_v2` (`R=4`) | 129.6 us | 538.1 MB | 113.6 us (87.7%) | 4.4 us (3.4%) | 44.5 us (34.4%) | 90.6 us (69.9%) |
| `e4m1_v2_nk8_int` (`R=4`) | **128.8 us** | **403.8 MB (-25.0%)** | 100.3 us (77.8%) | **102.5 us (79.6%)** | 40.2 us (31.2%) | 90.2 us (70.0%) |
| `fp8_v2` (`R=32`) | 136.5 us | 545.4 MB | 118.0 us (86.5%) | 4.4 us (3.2%) | 45.8 us (33.6%) | 91.5 us (67.0%) |
| `e4m1_v2_nk8_int` (`R=32`) | **127.3 us** | **411.2 MB (-24.6%)** | 104.7 us (82.3%) | **101.0 us (79.4%)** | 40.3 us (31.7%) | 94.0 us (73.9%) |
| `fp8_v2` (`R=128`) | 162.1 us | 570.6 MB | 139.9 us (86.3%) | 4.8 us (3.0%) | 62.7 us (38.7%) | 141.8 us (87.5%) |
| `e4m1_v2_nk4_int` (`R=128`) | 162.9 us | **436.3 MB (-23.5%)** | 128.0 us (78.6%) | 124.3 us (76.3%) | 62.2 us (38.2%) | 137.0 us (84.1%) |

At `R=32` (C32 batched verify), activation + output traffic pushes FP8's DMA time to `118.0 us`, whereas 6-bit's
25% lower weight traffic keeps all three critical engines balanced (`DMA 104.7 us`, `VecE 101.0 us`,
`TenE 94.0 us`), making 6-bit **faster end-to-end than FP8**.

## 3. Numerical Accuracy (`shift=5`)

On-device parity (`H=8192, I=4096`, `R=4` and `R=128`, `d <= 11`):
- `max_abs_diff` vs `fp8_v2`: **`0.000e+00`** (bit-identical)
- `rel_l2` vs exact FP32 MXFP4 oracle: `1.80e-5` (`R=4`), `3.25e-5` (`R=128`) (BF16 hidden rounding only)

Per-spread analytical bound (`E2M1` codes under `shift=5`, relative to channel max `192.0`):

| Per-channel spread `d = g - e` | Max block weight / ch max | `FP8 E4M3` max err | 6-bit `E4M1` (RNE) max err | Exact E2M1 codes |
|---|---:|---:|---:|---:|
| `d = 0..11` (`24,576x` range) | `6.0 .. 2.9e-3` | `0` | **`0` (bit-exact)** | **16 / 16** |
| `d = 12` | `1.5e-3` | `0` | `2.04e-5` | 12 / 16 |
| `d = 13` | `7.3e-4` | `0` | `2.04e-5` | 8 / 16 |
| `d >= 14` | `<= 3.7e-4` | `5.09e-6` | `2.04e-5` | 2-4 / 16 |

Even under an adversarial channel where 1 block is `+13` exponents above all other 255 blocks (`37.3%` nonzero
low-2-bits), full FFN `rel_l2` vs FP32 MXFP4 oracle is `5.54e-4` with offline RNE rounding (`2.42e-4` for a 5%
`d=12` tail).

## 4. 16-Chip Serving Impact (`trn2.48xlarge`, 64 LNC=2 cores)

### HBM Capacity Unlocked (`tools/hbm_budget.py`)
- Routed experts per core (`63` MoE layers x `4` local experts = `252` experts): `15.750 GiB -> 11.812 GiB`
- **HBM freed:** **`+3.938 GiB/core` = `+252.0 GiB` node-wide**
- **C32 (`v1cpsg8-c32`, FP8 global KV = `0.5156 MiB/page`, local = `3.0 MiB/page`):**
  `+7,819` global pages/rank (**3.17x** the 3,600-page baseline), or double local pages (`128 -> 256`,
  `0.375 GiB`, unlocking `prefill_chunk=2048`) **plus** `+7,074` global pages/rank.
- **C1 (`v1cp-c32`, BF16 global KV = `1.0 MiB/page`):**
  `+4,032` global pages/rank (**2.97x** the 2,050-page baseline).

### `merlin.serving.ergo.sim.replay` Projection (`agentx-mini`, cost side only)

Run directly with `python -m merlin.serving.ergo.sim.replay --profile {C32,C1} --trace agentx-mini --compare-cost decode_moe_scale=...`:

| Profile | Variant | `decode_moe_scale` | tok/s/chip | mean decode step | ITL p50 |
|---|---|---:|---:|---:|---:|
| C32 | Baseline (FP8) | `1.000` | 135.3 | 169.1 ms | 60.1 ms |
| C32 | **6-bit E4M1 (`R=4` ratio)** | `1.020` | **135.0 (-0.2%)** | **170.0 ms (+0.5%)** | **60.4 ms (+0.5%)** |
| C32 | **6-bit E4M1 (`R=32` ratio)** | `0.957` | **135.9 (+0.4%)** | **167.1 ms (-1.2%)** | **59.5 ms (-1.1%)** |
| C1 | Baseline (FP8) | `1.000` | 198.7 | 38.6 ms | 77.3 ms |
| C1 | **6-bit E4M1 (`R=1` ratio)** | `1.031` | **197.3 (-0.7%)** | **39.4 ms (+1.9%)** | **78.8 ms (+1.9%)** |

*(Note: `agentx-mini` has `0/0` host KV spills, so the table measures the compute trade-off alone; the capacity
gain from `+3.94 GiB/core` of extra KV pool and `prefill_chunk=2048` is pure upside on top.)*

## 5. Recommendation & Integration Path

**Go for production follow-up behind `ERGO_MOE_E4M1_6BIT=1`:**
1. Audit the real Ergo checkpoint's `d >= 12` histogram and run the 1-layer / full-model KL parity check with
   `moe_e4m1_layout.round_e4m1_u8(..., rne=True)`.
2. Wire `moe_e4m1_layout` (`up_e4m1_packed` / `down_e4m1_packed`, `up_e4m1_canonical` / `down_e4m1_canonical`)
   into `moe_device.ep_layer_weights` and `moe_kl.kl_experts`, and drop the 8-op VectorE unpack + ScalarE
   evacuation loop into `moe_ep_decode` (`nk=8, interleave_c`) and `moe_ep_prefill` (`nk=4, prefetch`) under an
   opt-in flag `ERGO_MOE_E4M1_6BIT=1`.
3. Re-size `global_pages` / `local_pages` in `service/settings.py` (using `tools/hbm_budget.py`) to capture the
   `+3.94 GiB/core` headroom.
