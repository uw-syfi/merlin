# Known Dead Ends (`merlin/serving/qwen3_8_27b`)

Verified hardware pitfalls recorded during the 37-round `trn2.3xlarge` bring-up:

1. **Non-bit-identical NKI GDN rounding flips greedy near-ties (Rounds 5–7):**
   - The initial fused NKI GDN decode kernel matched FP32 tolerance on random tensors but flipped a greedy near-tie token on the 12-prompt Transformers accuracy gate.
   - **Resolution:** `gdn_decode_nkired` (`nki_gdn.py`) matches `layers.gdn_recurrent_step(..., mode="red")` bit-identically and passed the gate in Round 13 (`498.5 → 584.4 tok/s`).
2. **In-graph `ssm_state.copy_()` adds a full FP32 write-back pass:**
   - Mutating the `[B, nv, 128, 128]` FP32 GDN state via `copy_()` inside XLA graphs lowered an extra HBM copy pass.
   - **Resolution:** Return the updated state functionally (`QWEN_GDN_STATE=functional`) for XLA paths and rebind double-buffered references in the engine; use true in-place mutation only inside the single-pass NKI decode kernel.
3. **DMA-transpose K^T slower than PE transpose in NKI decode attention (`nki_attn.py`):**
   - Software DGE transpose took `~3.1 ms/call` and hardware DGE `0.65 ms/call`, versus `0.31 ms/call` loading K rows in their natural `[pos, hd]` layout and transposing via `nc_transpose` on TensorE.
