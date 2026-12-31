# DeepSeek-V4.1-Flash Trainium2 Performance Simulator

Pure-Python (zero PyTorch / Neuron SDK dependency) architecture, memory, and virtual-clock serving simulator for **`deepseek-ai/DeepSeek-V4.1-Flash`** on AWS Trainium2 (`trn2.48xlarge`), built on Merlin's shared [`merlin.sim`](../../sim/__init__.py) contract.

## Modeled Architecture (`deepseek-ai/DeepSeek-V4.1-Flash`)
- **Causal Encoder-Decoder (CED):** 40-layer MoE backbone split into a 20-layer causal encoder (`~8B` active prefill) + 20-layer decoder (`~16B` active decode), with **128-token SWA Bounded Replay** on hand-off / cache hit.
- **CSA2 + Hierarchical 2-Level Indexer:** Only 4 global KV-source layers (`[2, 8, 14, 20]`, 2:1 learned softmax compression on L2–19) and 8 indexer layers (`[2, 8, 14, 20, 24, 28, 32, 36]`, `index_topk=512`), with decoder Reindex layers bounded to L20's `16,384`-token candidate pool (O(1) w.r.t. 1M context).
- **MoE FFN:** 384 routed FP4 experts + 1 shared (`top_k=6`, `H=5120`, `moe_inter=2304`), evaluated across Trn2 weight formats (`e4m1_6bit`, `fp8`, `mxfp4` sw-dequant, `mxfp4_ideal`).
- **Single-Pass mHC** (`hc_mult=4`), **Engram Host-DRAM Memory** (`196B` params / `~189 GiB` in host RAM at L1 & L14), and **3-layer DSpark Drafter** (`block_size=5`).

## Usage (CPU-only)

```bash
# 1. HBM & Host-DRAM capacity table (8 vs 16 chips, weight & KV formats)
python3 -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode memory

# 2. Decode/verify & CED prefill step sweep up to 1M context
python3 -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode sweep --regime target --chips 8

# 3. Closed-loop AgentX replay (8P:8D vs colocated) & A/B ablation
python3 -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode replay --deployment 8p8d --trace agentx-c32
python3 -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode replay --deployment 8p8d --trace agentx-c32 \
    --compare ced_enabled=false

# 4. Concurrency & deployment Pareto sweep (C=1..128)
python3 -m merlin.serving.deepseek_v4_1_flash.sim.replay --mode pareto --regime target
```
