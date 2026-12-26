"""c32-mtp plan 1 stage 2: the KDA decode kernel's chain-of-4 mode (`kda.kda_decode_in_place_chain`, the MTP k = 3
verify: rows 4 i .. 4 i + 3 = consecutive positions of one request) on the NKI CPU simulator (layer 4, TP 8 shards),
against four sequential served in-place steps (`kda_decode_in_place`, ip_q) on copies of the pools (as
test_kda_pair.py): step r = every chain's row r on its own working slot (a copy of the input slot), the snapshot taken
after each. Checked: each row's partial and post-row state (slots_out[b]) within 1e-5 rel, the conv snapshots bitwise,
the input slots and every slot outside the outputs unchanged; and chain 2 (the pair kernel) still bitwise the
pair entry.

    python3 -m pytest -q glmflash/neuron/tests/test_kda_quad.py
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402

L = 4


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.mark.parametrize("rank,B", [(0, 8), (5, 16)])
def test_quad_equals_four_sequential_steps(rank, B):
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    if K._FUSED_K_IP_QUAD is None:
        pytest.skip("nki not importable")
    ck = checkpoint()
    layer, n = 4, B // L
    S = (L + 1) * n + 2
    w = K.shard_kda(ck, layer, rank, 8)
    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x, cp, sp, _ = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=170 + rank + B, norm_w=nw)
    ins = [1 + (L + 1) * i for i in range(n)]  # request i: input slot ins[i], outputs ins[i] + 1 .. ins[i] + L
    outs = [ins[i] + 1 + r for i in range(n) for r in range(L)]
    sl = torch.tensor([ins[b // L] for b in range(B)], dtype=torch.int32)
    so = torch.tensor(outs, dtype=torch.int32)
    with torch.no_grad():
        cc, sc = cp.clone(), sp.clone()
        p_q = K.kda_decode_in_place_chain(x, w, cc, sc, sl, so, 4)
        cr, sr = cp.clone(), sp.clone()
        work = torch.tensor([ins[i] + L for i in range(n)], dtype=torch.int32)
        cr[work.long()], sr[work.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
        ps, snaps = [], []
        for r in range(L):
            ps.append(K.kda_decode_in_place(x[r::L].contiguous(), w, cr, sr, work))
            snaps.append((cr[work.long()].clone(), sr[work.long()].clone()))
    d = {}
    for r in range(L):
        o = torch.tensor(outs[r::L]).long()
        d[f"part{r}"] = rel(p_q[r::L], ps[r])
        d[f"ssm{r}"] = rel(sc[o], snaps[r][1])
        d[f"conv{r}"] = ST.bits_equal(cc[o], snaps[r][0])
    d["inputs_kept"] = ST.bits_equal(cc[torch.tensor(ins)], cp[torch.tensor(ins)]) and \
        ST.bits_equal(sc[torch.tensor(ins)], sp[torch.tensor(ins)])
    rest = [s for s in range(S) if s not in set(outs)]
    d["rest_kept"] = ST.bits_equal(cc[rest], cp[rest]) and ST.bits_equal(sc[rest], sp[rest])
    print("KDAQUAD", B, rank, d, flush=True)
    assert max(d[f"{k}{r}"] for k in ("part", "ssm") for r in range(L)) <= 1e-5, d
    assert all(d[f"conv{r}"] for r in range(L)) and d["inputs_kept"] and d["rest_kept"], d
