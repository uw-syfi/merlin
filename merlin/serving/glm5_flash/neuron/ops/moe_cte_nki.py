"""The non-default prefill control `moe.routed_cte_hybrid` (rounds 1-14's prefill path): nkilib `moe_cte` with the
`shard_on_i_hybrid` implementation and `num_static_block=0`, called directly (round 15: no vLLM-Neuron import remains
in glmflash). `moe_cte_bf16_hybrid` passes nkilib exactly the spec and arguments the inherited
vLLM-Neuron `functional.moe_cte` wrapper built for that call (shard-on-block defaults, POST_SCALE fp32 affinities, bf16
compute, skip_token, accumulating output, the clamped-SwiGLU limits, no quantization scales, no ep_rank); the caller
applies `wrap_nki` and launches it on the LNC2 grid (`[2]`), as vLLM-Neuron did. BF16 experts [E, H, 2, I] / [E, I, H]
(the caller's transient dequantized copy)."""

import nki.language as nl
from nkilib.core.moe.moe_cte.moe_cte import (ActFnType, BlockShardStrategy, ExpertAffinityScaleMode,
                                             MoECTEImplementation, MoECTESpec, QuantizationConfig, ShardOnBlockConfig,
                                             ShardOnIConfig, SkipMode, moe_cte)

LIMIT = 10.0  # clamped SwiGLU: gate <= 10, up in [-10, 10]
BLOCK = 256  # moe_cte shard_on_i_hybrid block (the kernel asserts B % 256 == 0)


def moe_cte_bf16_hybrid(hidden_states, expert_affinities_masked, gate_up_proj_weight, down_proj_weight,
                        token_position_to_id, block_to_expert, conditions):
    spec = MoECTESpec(
        implementation=MoECTEImplementation.shard_on_i_hybrid,
        shard_on_block=ShardOnBlockConfig(n_block_per_iter=1, block_sharding_strategy=BlockShardStrategy.PING_PONG,
                                          n_static_blocks=-1, n_dynamic_blocks=-1, top_k=1, ep_degree=1,
                                          use_packed_scales=False),
        shard_on_I=ShardOnIConfig(checkpoint_activation=False, expert_affinity_multiply_on_I=False,
                                  num_static_block=0))
    return moe_cte(hidden_states=hidden_states, expert_affinities_masked=expert_affinities_masked,
                   gate_up_proj_weight=gate_up_proj_weight, down_proj_weight=down_proj_weight,
                   token_position_to_id=token_position_to_id, block_to_expert=block_to_expert, block_size=BLOCK,
                   spec=spec, conditions=conditions, gate_and_up_proj_bias=None, down_proj_bias=None,
                   quantization_config=QuantizationConfig(gate_up_proj_scale=None, down_proj_scale=None),
                   gate_up_activations_T=None, down_activations=None, activation_function=ActFnType.SiLU,
                   skip_dma=SkipMode(skip_token=True, skip_weight=False), compute_dtype=nl.bfloat16,
                   is_tensor_update_accumulating=True,
                   expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
                   gate_clamp_upper_limit=LIMIT, gate_clamp_lower_limit=None, up_clamp_upper_limit=LIMIT,
                   up_clamp_lower_limit=-LIMIT, ep_rank=None)
