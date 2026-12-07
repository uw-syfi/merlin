# Qwen3.8-Flash-Next CPU reference (correctness oracle)

This is a pure-PyTorch, CPU-only implementation of the **text model** of `Qwen/Qwen3.8-Flash-Next` (BF16 checkpoint at
`FLASHNEXT_MODEL_DIR` / `/models/Qwen3.8-Flash-Next`). The Trainium engine is checked against it layer by layer. Every
dimension comes from `config.json`. By default compute runs in fp32 on BF16 weights; `dtype=torch.bfloat16` is also
supported. Semantics follow the vLLM fork at
`ServingStudioSim/alignment/profiler/vllm/vllm/models/qwen4_exp/` (cited below as `nvidia/…`, `amd/…`, `common/…`).
Paths under `model_executor/…` and `third_party/…` are relative to that fork's `vllm/` package.

```python
from flashnext.reference import FlashNextReference
m = FlashNextReference(layers=[0, 1, 2, 3])          # truncated: + final mixer + lm_head
tr = {}; out = m.forward(ids, trace=tr)               # full sequence, no cache; tr = per-layer tensors
st = m.new_state(); m.forward(ids[:30], st); m.forward(ids[30:31], st)   # incremental, explicit state
FlashNextReference().generate(prompt_ids, 64, stop_ids=(248046, 248044))  # all 48 layers, greedy
```

## Module map (reference → fork source)

| Reference | Function(s) | Fork source |
| --- | --- | --- |
| `weights.py` | `Checkpoint` (lazy, per-tensor), `ShardedRowTable` (memmap row gather of the 102 GB PLE table) | `nvidia/ngram_embedding.py:870-916` (shard layout) |
| `config.py` | `TextConfig.from_model_dir` | `config.py`, `transformers_utils/configs/qwen3_next.py` |
| `ops/norms.py` | `rms_norm`, `gemma_rms_norm` (1+w), `grouped_gemma_rms_norm`, `rms_norm_gated`, `l2_norm` | `common/hyperconnection.py:55-87`, `model_executor/layers/layernorm.py:216-310` |
| `ops/rope.py` | `rope_cos_sin`, `apply_rope_neox` | `rotary_embedding/base.py:80-91`, `nvidia/model.py:846-852` |
| `ops/hyperconnection.py` | `hc_mix`, `hc_combine` | `common/hyperconnection.py:203-242`, `nvidia/hyperconnection.py`, `nvidia/ops/hc.py` |
| `ops/gdn.py` | `gdn_in_proj`, `gdn_causal_conv1d`, `gdn_split_qkv`, `gdn_gating`, `gdn_chunked` (prefill), `gdn_recurrent` (decode), `gdn_output` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py`, `…/l2norm.py` |
| `ops/qsa.py` | `qsa_project`, `indexer_project`, `indexer_compress`, `indexer_scores`, `indexer_select`, `qsa_sparse_attention`, `qsa_output` | `nvidia/qsa.py`, `nvidia/indexer_qsa.py`, `nvidia/ops/qsa_indexer.py`, `amd/ops/qsa.py`, `common/qsa_cache.py` |
| `ops/moe.py` | `moe_router`, `routed_experts`, `expert_mlp`, `shared_expert` | `model_executor/models/qwen3_next.py:140-260`, `qwen2_moe.py:84-121` |
| `ops/ple.py` | `ple_ngram_ids`, `ple_gather`, `ple_gate`, `ple_short_conv` | `nvidia/ple_layer.py`, `nvidia/ops/ple.py`, `nvidia/ngram_embedding.py`, `nvidia/model_state.py` |
| `ops/head.py` | `embed`, `lm_head` | `nvidia/model.py:505-506, 840-841` |
| `model.py` | `FlashNextReference` (`gdn_block`, `qsa_block`, `moe_block`, `ple_block`, `layer_forward`, `forward`, `generate`), `ModelState`/`GDNState`/`QSAState`/`PLEState` | `nvidia/model.py:173-590` |
| `mtp.py` | `MTPHead` (prelude, QSA layer, mixer, shared lm_head) | `nvidia/mtp.py`, `v1/spec_decode/llm_base_proposer.py:844-850` |
| `generate.py` | tokenizer + `chat_template.jinja`, greedy CLI | — |

`trace` keys for each layer `i` are `layers.i.{ple.ngram_ids, ple_out, attn_in, attn_out, attn_inj, mlp_in,
mlp_out, mlp_inj, out, moe.topk_ids, moe.topk_weights, qsa.indices}`. Global keys are `embed` and `final.sample`.
`out` is the materialised 4-stream state `[T, 4*2560]` after the layer.

### State

| Layer kind | State | Shape |
| --- | --- | --- |
| GDN | `conv` | `[10240, 3]`, the last 3 conv inputs |
| GDN | `ssm` | `[48, 128(k), 128(v)]` fp32. The fork stores this transposed, `[HV, V, K]`. |
| QSA | `k`, `v` | `[S, 2, 256]`, after norm and RoPE |
| QSA | `raw_k` | `[S, 128]`, indexer keys before the norm |
| QSA | `comp_k` | `[S//4, 128]` |
| PLE (layer 1) | `conv` | `[10240, 9]` |
| PLE (layer 1) | `ngram_context` | the last 2 tokens |

The MTP head keeps its own `ModelState`.

## Semantics notes (resolved choices)

**Residual stream and hyper-connections**
- **Residual = 4 hyper-connection streams.** `embed(ids).repeat(1, 4)` (`nvidia/model.py:506`). There is no
  embedding scale and no final RMSNorm. The final `hyper_connection_mixer` (mix only, with no inject weight) produces
  the sampled stream, which goes to `lm_head` (`nvidia/model.py:577-590`).
- **HC mix.** The mix is a per-stream Gemma RMSNorm `(1+w)` with a `[10240]` affine. Then:
  - `lora = silu((xn·Wdown)/4)` and `gate = lora·Wup`;
  - `out = mean_s(sigmoid(gate_s)·xn_s)`.

  The injection logits are `xn·Winject`. In the following combine, a stream gets `res + out·2·sigmoid(inj/4)`
  (`common/hyperconnection.py:203-242`, `nvidia/ops/hc.py:100,152-156,226`). The fork delays each combine into the
  next module's mix. The reference materialises it immediately, which is mathematically identical. The fork rounds
  the combined state to BF16 before the norm; the fp32 reference does not round.

**PLE block (layer index 1)**
- **Placement.** The PLE block runs on the materialised streams before the attention mix (`nvidia/model.py:290-306`):
  `streams + (gated + silu(dilated_conv(norm_conv(gated))))`.
- **Gate.** The gate is `sigmoid(sign(d)·sqrt(max(|d|,1e-6)))`, where
  `d = <GemmaNorm(key_s), GemmaNorm(stream_s)>/sqrt(2560)` (`nvidia/ops/ple.py:213-235`).
- **Value.** The value (2560) is shared by all streams.
- **Conv.** The conv has kernel 4, dilation 3 and a 9-token state (`nvidia/ops/ple.py:395-421`).
- **N-gram ids.**
  - Hash: `XOR_i tok[t-i]·m[i]`, in int64, then `remainder(size_h) + offset_h`.
  - Heads: 8 bigram heads, then 8 trigram heads.
  - Boundaries: positions before the sequence start, and positions at or before the last EOS before `t`, become EOS.
  - Chunked prefill: the context is the previous 2 tokens.

  Sources: `nvidia/ngram_embedding.py:731-837`, `ops/ple.py:76-106`, `model_state.py:67-93`. The checkpoint's
  `layer_multipliers`, `ngram_heads_vocab_sizes` and `ngram_heads_offsets` are used directly, and a test checks the
  multipliers against the fork's splitmix64 formula. Table row `id` lives in `shard_{id // 2500012}` (there are 128
  shards).

**GDN**
- **Layout.** Flat Qwen3.5 layout: `in_proj_qkv → [q|k|v]`, plus separate `z`, `b` and `a` projections.
- **Front end.**
  1. Causal depthwise conv (k=4) with SiLU.
  2. L2-norm of q and k, with eps 1e-6 inside the sqrt.
  3. Value head `h` uses key head `h // 3`.
  4. Scale `128^-0.5`.
  5. `g = -exp(A_log)·softplus(a+dt_bias)` and `beta = sigmoid(b)`.
- **Output.** `RMSNorm(o)·w·sigmoid(z)`. Note the gate is **sigmoid**, because `output_gate_type="sigmoid"`; it is
  not SiLU. The norm weight here is plain `w`, not `(1+w)`.
- **Prefill and decode forms.** Prefill uses the chunked WY form (chunk 64). Decode uses the recurrence.

**QSA attention**
- **Projections.**
  - `q_proj` packs `[q_h | gate_h]` per head.
  - q and k get a per-head Gemma RMSNorm.
  - RoPE is NeoX style on the first 64 of 256 channels, with theta 1e7.
  - Text-only M-RoPE is plain RoPE, because the three position streams are equal.
- **GQA.** There are 24 query heads and 2 KV heads, so query head `h` uses KV head `h // 12`. The scale is `1/16`.
- **Output gate.** `sigmoid(gate)` is applied before `o_proj`.

**QSA indexer**
- **Projection.** `index_qk_proj → [4×128 q | 128 raw k]`. The q part gets Gemma norm and RoPE at the token position.
  The raw k is cached without a norm.
- **Compressed key.** Compressed key `j` = `RoPE_{4j}(GemmaNorm(mean(raw_k[4j..4j+3])))`. It becomes visible once
  token `4j+3` exists (`amd/ops/qsa.py:506-543`, `common/qsa_cache.py:175-185`).
- **Score.** `Σ_h relu(q_h·k)/sqrt(128)`.
- **Selection.** Keep the top `2048/4 = 512` of the `min((p+1)//4, seq//4)` visible blocks. Expand them to tokens and
  add the causal tail `[(p+1)//4·4, p]` (`nvidia/ops/qsa_indexer.py:236-264`).
- **Consequences.**
  - Rows with `(p+1)//4 ≤ 512` (that is, `p ≤ 2050`) attend densely and causally.
  - Above that, a row attends exactly `2048 + (p+1)%4` tokens.
  - When `(p+1)%4 == 0`, the current token is attended only if its block is in the top-k.
- **Implementation.** The sparse attention is implemented as dense softmax under the selection mask. The math is the
  same as the gather kernel.

**MoE**
- **Routing.** Softmax over 512 experts, top-10, renormalised. There are no groups, no bias and no scaling.
- **Experts.** The expert weights are `gate_up_proj [E, 1280, 2560]`, with the **gate rows first**, and
  `down_proj [E, 2560, 640]`.
- **Shared expert.** `sigmoid(x·w_gate)·down(silu(gate(x))·up(x))`.

**MTP**
- **Inputs.** `e = fc_embedding(GemmaNorm(embed(tok_{t+1})))` and
  `h = fc_hidden(GemmaNorm_{10240}(hidden_t))`, applied per stream. The norm runs over all 10240 channels; it is not
  grouped. The streams are `h + e`, with unit injection.
- **Layer and head.** One QSA layer, then the MTP mixer, then the shared `lm_head`.
- **Alignment.** Row `t` gets position `t`. Its hidden input is the target's final multi-stream state before the mixer.

## Open questions and caveats

- **Top-k tie order.** When more than 512 blocks are visible, the CUDA top-k kernels define no order among blocks
  with equal scores. Ties are possible when several blocks score exactly 0 after the ReLU. The reference breaks ties
  towards the lower block index, using a stable sort.
- **Expert gate/up order.** The order `gate_up_proj = [gate; up]` comes from the HF fused-expert convention. The fork
  source that loads the 3D tensors was not located. The coherent 48-layer output strongly supports this order,
  because swapping the halves would not be coherent.
- **Rounding.**
  - The reference does not reproduce the fork's BF16 rounding points (HC combine before the norm, PLE gate
    intermediates, the KV cache, indexer q/k in BF16 or FP8, BF16 router logits). In fp32 mode it is "exact math".
  - In BF16 mode, tensors round at op boundaries, but not at the fork's exact points.
  - Expect fp32-versus-engine differences of BF16 size. Top-k expert and indexer selection can flip on near-ties.
- **MTP later steps.** Later MTP steps reuse step-0 top-k indices in the fork (`skip_topk`). The reference recomputes
  the selection, which only matters beyond 2048 tokens. Multi-step drafting (feeding `out["hidden"]` back) is not
  wrapped in a helper.
- **Scope.** There is no batching or padding: one sequence per state. The vision tower is ignored.

## Tests and results

Run `.cpuenv/bin/python -m pytest flashnext/reference/tests -q`. All 24 pass in 63 s on this host. The
whole checkpoint is memory-mapped lazily and was in the page cache. Set `FLASHNEXT_SKIP_FULL=1` to skip the two
full-48-layer tests.

| Test | What it checks | Result |
| --- | --- | --- |
| `test_gdn.py` | Chunked form equals the recurrence. It covers T in {1, 37, 64, 130, 200}, chunks {16, 32, 64}, with and without an initial state, a split prefill, layer 0 with real weights (48/16 heads, 128 dims), and the conv run incrementally. | rel err < 1e-5 (synthetic), < 1e-4 (real) |
| `test_ops.py` | N-gram ids against brute force, including EOS boundaries and chunked context; hash buffers against the fork formula; the PLE dilated conv against `F.conv1d` and incrementally; HC unit injection; indexer selection, dense below the budget and top-k plus tail above it. | pass |
| `test_incremental.py` | Layers 0-3 (GDN, GDN+PLE, GDN, QSA): full forward against prefill-then-decode. Cases: 48 tokens; 150 tokens with chunk edges at 1/2/65/66/129/133; **2200 tokens** (prefill 1900, chunk to 2150, then 50 single-token decodes) across the 2048 budget. It also asserts that rows `p ≥ 2051` select exactly `2048+(p+1)%4` tokens. | logits rel err 9e-7 (48 tok), 7e-7 (2200 tok); argmax agreement 100% |
| `test_mtp.py` | MTP incremental equals full (truncated model). On the full model, teacher-forced draft top-1 acceptance on the "sky" answer. | rel err < 2e-5; **acceptance 0.71** |
| `test_generate.py` | Full 48-layer greedy chat generation contains "Paris" and ends with `<|im_end|>`. | pass |

### Full-model greedy generation (48 layers, fp32 compute)

Command: `.cpuenv/bin/python -m flashnext.reference.generate --prompt "…" --max-new-tokens N --out logs/….json`.
The chat template is used with `enable_thinking=False`. Records are in `logs/ref_gen_*.json`.

1. **France prompt** (24 tokens). The prompt is
   `<|im_start|>user\nWhat is the capital of France? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`.
   - Output ids: `[760, 6511, 314, 9338, 369, 11751, 13, 248046]`
   - Text: **"The capital of France is Paris."** followed by `<|im_end|>`.
2. **Sky prompt**: "Explain in three sentences why the sky is blue." (23 tokens). It produced 87 tokens in 38 s.
   > Sunlight enters Earth's atmosphere and scatters in all directions, but shorter blue wavelengths are scattered more
   > strongly than other colors due to a phenomenon known as Rayleigh scattering. This scattered blue light reaches our
   > eyes from all parts of the sky, creating the illusion that the entire dome above us is blue. Consequently, we
   > perceive the sky as blue rather than white or another color because our eyes are most sensitive to this dominant
   > scattered wavelength.

   Output ids: `[29108, 4009, 27891, 8964, 579, 16078, 321, 1100, 9872, 303, 660, 17425, 11, 694, 22602, 6105, 89661,
   513, 35742, 777, 16025, 1056, 975, 7736, 4016, 310, 264, 24057, 3750, 430, 12870, 60845, 69377, 13, 1061, 35742,
   6105, 3000, 23716, 1004, 6213, 494, 660, 5306, 314, 279, 12515, 11, 6611, 279, 39472, 421, 279, 4307, 55419, 3294,
   586, 369, 6105, 13, 50275, 11, 567, 42918, 279, 12515, 430, 6105, 4598, 1056, 4022, 466, 2361, 1829, 1521, 1004,
   6213, 513, 1379, 15739, 310, 411, 23681, 35742, 43796, 13, 248046]`
3. **Sky prompt with `--dtype bfloat16`.** The output is identical to the fp32 run for the first 38 tokens and stays
   coherent ("…This scattered blue light is what reaches our eyes…"). It produced 86 tokens.
