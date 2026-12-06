"""gpu-mtp plan 4 stage 3: the KDA decode kernel's pair mode (`kda.kda_decode_in_place_pair`, the C 128 MTP k = 1
verify: rows 2 i, 2 i + 1 = consecutive positions of one request) on the NKI CPU simulator (layer 4, TP 8 shards),
against two sequential served in-place steps (`kda_decode_in_place`, ip_q) on copies of the pools: step 1 = every
pair's first row on its own working slot (a copy of the input slot), the snapshot taken; step 2 = every second row on
the same working slots. Checked: each row's partial and post-row state (pair: slots_out[b]) within 1e-5 rel (the
simulator's matmuls depend on the call's B), the conv snapshots bitwise (exact bf16 taps), the second row's state far
from the one an independent-row call computes (the chaining matters), the input slots and every slot outside the
outputs unchanged.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_pair.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.mark.parametrize("rank,B", [(0, 4), (5, 8), (3, 32)])
def test_pair_equals_two_sequential_steps(rank, B):
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    if K._FUSED_K_IP_PAIR is None:
        pytest.skip("nki not importable")
    ck = checkpoint()
    layer, n = 4, B // 2
    S = 3 * n + 2
    w = K.shard_kda(ck, layer, rank, 8)
    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x, cp, sp, _ = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=150 + rank + B, norm_w=nw)
    ins = [1 + 3 * i for i in range(n)]  # request i: input slot 1 + 3 i, outputs 2 + 3 i (row 0), 3 + 3 i (row 1)
    outs = [s for i in range(n) for s in (2 + 3 * i, 3 + 3 * i)]
    sl = torch.tensor([ins[b // 2] for b in range(B)], dtype=torch.int32)
    so = torch.tensor(outs, dtype=torch.int32)
    with torch.no_grad():
        cc, sc = cp.clone(), sp.clone()
        p_pair = K.kda_decode_in_place_pair(x, w, cc, sc, sl, so)
        # reference: working slots = copies of the input slots at the outputs' row-1 slots, two served steps
        cr, sr = cp.clone(), sp.clone()
        work = torch.tensor([3 + 3 * i for i in range(n)], dtype=torch.int32)
        cr[work.long()], sr[work.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
        p1 = K.kda_decode_in_place(x[0::2].contiguous(), w, cr, sr, work)
        snap_c, snap_s = cr[work.long()].clone(), sr[work.long()].clone()
        p2 = K.kda_decode_in_place(x[1::2].contiguous(), w, cr, sr, work)
        # independent rows (today's stand-in): row 1 from the input state, not row 0's
        ci, si = cp.clone(), sp.clone()
        wi = torch.tensor([3 + 3 * i for i in range(n)], dtype=torch.int32)
        ci[wi.long()], si[wi.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
        K.kda_decode_in_place(x[1::2].contiguous(), w, ci, si, wi)
    o0 = torch.tensor(outs[0::2]).long()
    o1 = torch.tensor(outs[1::2]).long()
    d = dict(part0=rel(p_pair[0::2], p1), part1=rel(p_pair[1::2], p2), ssm0=rel(sc[o0], snap_s),
             ssm1=rel(sc[o1], sr[work.long()]), conv0=ST.bits_equal(cc[o0], snap_c),
             conv1=ST.bits_equal(cc[o1], cr[work.long()]), chained=rel(si[wi.long()], sr[work.long()]),
             inputs_kept=ST.bits_equal(cc[torch.tensor(ins)], cp[torch.tensor(ins)])
             and ST.bits_equal(sc[torch.tensor(ins)], sp[torch.tensor(ins)]))
    rest = [s for s in range(S) if s not in set(outs)]
    d["rest_kept"] = ST.bits_equal(cc[rest], cp[rest]) and ST.bits_equal(sc[rest], sp[rest])
    print("KDAPAIR", B, rank, d, flush=True)
    assert max(d["part0"], d["part1"], d["ssm0"], d["ssm1"]) <= 1e-5, d
    assert d["conv0"] and d["conv1"] and d["inputs_kept"] and d["rest_kept"], d
    assert d["chained"] > 1e-4, d
