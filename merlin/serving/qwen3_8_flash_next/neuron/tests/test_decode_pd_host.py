"""CPU, no NKI: decode_pd's host-side bookkeeping of the fused MoE self-test (plan 62's residual)."""

import torch

from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP


def test_self_test_host_operands_are_released():
    """fused_device_weights(keep_host=True) keeps the first layer's host operands (kernel operands, per-channel
    weights, the checkpoint's FP8 experts) for fused_self_test; release_host_test drops them and reports their
    bytes, nested dicts included (fused_self_test then raises "no host operands kept")."""
    DP._HOST_TEST.clear()
    DP._HOST_TEST.update(op={"w_gu": torch.zeros(4, 8, dtype=torch.bfloat16)},
                         wpc={"w": torch.zeros(2, 2), "s": [torch.zeros(3)]},
                         ref={k: torch.zeros(5, dtype=torch.uint8) for k in DP.DROP_KEYS}, gate=torch.zeros(2, 2),
                         es=8)
    want = 4 * 8 * 2 + 2 * 2 * 4 + 3 * 4 + 5 * len(DP.DROP_KEYS) + 2 * 2 * 4
    assert DP.release_host_test() == want and not DP._HOST_TEST
    assert DP.release_host_test() == 0
