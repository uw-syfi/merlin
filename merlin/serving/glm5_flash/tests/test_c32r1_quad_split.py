"""c32r1 plan 2: `kda.kda_decode_in_place_chain` with QUAD_SPLIT 8 runs B = 16 rows as two quad-kernel calls of 8 rows
(2 chains each) whose per-row outputs, in row order, equal one call over all 16 rows. CPU: a stand-in kernel that
records its calls and derives each row's outputs from its own inputs only (as the kernel's rows are independent
across chains)."""

from __future__ import annotations

import torch

from merlin.serving.glm5_flash.neuron.ops import kda


class _Fake:
    def __init__(self):
        self.calls = []

    def __getitem__(self, progs):
        return self

    def __call__(self, x, w_in_t, w_b_t, conv, ssm, slots, slots_out, *rest):
        self.calls.append((x.shape[0], slots.view(-1).tolist(), slots_out.view(-1).tolist()))
        B = x.shape[0]
        base = x.float().sum(1, keepdim=True) + slots.view(B, 1).float() * 10 + slots_out.view(B, 1).float()
        parts = torch.stack([base.expand(B, 6), 2 * base.expand(B, 6)])
        return parts, base.expand(B, 3), base.expand(B, 2) + 1


def test_split_equals_one_call(monkeypatch):
    fake = _Fake()
    monkeypatch.setattr(kda, "_FUSED_K_IP_QUAD", fake)
    monkeypatch.setattr(kda, "decode_fused_args", lambda x, w, c, s, sl, clamped=False: (
        x, None, None, c, s, kda.decode_slots(sl, c.shape[0], x.shape[0], clamped), None, None, None, None, None))
    monkeypatch.setattr(kda, "sum_parts", lambda p: p.sum(0))
    x = torch.randn(16, 5, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    conv, ssm = torch.zeros(29, 4), torch.zeros(29, 4)
    slots = torch.tensor([1] * 4 + [2] * 4 + [3] * 4 + [4] * 4, dtype=torch.int32)
    out = torch.tensor([17, 21, 25, 1, 18, 22, 26, 2, 19, 23, 27, 3, 20, 24, 28, 4], dtype=torch.int32)
    monkeypatch.setattr(kda, "QUAD_SPLIT", 0)
    p0, y0 = kda.kda_decode_in_place_chain(x, {}, conv, ssm, slots, out, 4, with_yin=True)
    assert [c[0] for c in fake.calls] == [16]
    fake.calls.clear()
    monkeypatch.setattr(kda, "QUAD_SPLIT", 8)
    p1, y1 = kda.kda_decode_in_place_chain(x, {}, conv, ssm, slots, out, 4, with_yin=True)
    assert [c[0] for c in fake.calls] == [8, 8]
    assert fake.calls[0][1] == slots[:8].tolist() and fake.calls[1][2] == out[8:].tolist()
    assert torch.equal(p0, p1) and torch.equal(y0, y1)
    p2 = kda.kda_decode_in_place_chain(x[:8], {}, conv, ssm, slots[:8], out[:8], 4)  # B 8: one call
    assert torch.equal(p2, p0[:8]) and [c[0] for c in fake.calls][-1] == 8
