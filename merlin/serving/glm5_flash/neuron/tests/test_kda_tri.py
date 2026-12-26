"""glm-agentx-uc-c64 plan 14 step 1: the KDA decode kernel on chains of 3 rows (`kda.kda_decode_in_place_chain` n 3, the
MTP k = 2 verify) on the NKI CPU simulator (layer 4, TP 8 shards), as test_kda_quad.py checks chains of 4: against three
sequential served one-row in-place steps (within 1e-5 rel, conv snapshots bitwise), with the last row stored into the
input slot (the service's ring rotation), and dead rows on scratch slot 0. Also bit for bit against the served chain-of-4
kernel: a chain of 3 is the first three rows of a chain of 4."""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402

N, B = 3, 24


def _setup(rank: int, S: int, rows: int):
    from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    K.build_chain(2)
    if K._FUSED_K_IP_TRI is None:
        pytest.skip("nki not importable")
    ck = checkpoint()
    x, cp, sp, _ = ST.kda_decode_vs_torch_inputs(rows, 8, S, seed=314 + rank,
                                                 norm_w=ck.get("layers.4.input_layernorm.weight"))
    return ST, K.shard_kda(ck, 4, rank, 8), x, cp, sp


def _rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@pytest.mark.parametrize("rank", [0, 5])
def test_chain3_equals_three_sequential_steps(rank):
    P = B // N
    S = (N + 1) * P + 1
    ST, w, x, cp, sp = _setup(rank, S, B)
    ins = [1 + (N + 1) * i for i in range(P)]  # request i: input slot, snapshots + 1, + 2; row 2 into the input slot
    outs = [ins[i] + 1 + r if r < N - 1 else ins[i] for i in range(P) for r in range(N)]
    work = torch.tensor([i + N for i in ins], dtype=torch.int32)  # the reference's working slots
    sl = torch.tensor([ins[b // N] for b in range(B)], dtype=torch.int32)
    with torch.no_grad():
        cc, sc = cp.clone(), sp.clone()
        part = K.kda_decode_in_place_chain(x, w, cc, sc, sl, torch.tensor(outs, dtype=torch.int32), N)
        cr, sr = cp.clone(), sp.clone()
        cr[work.long()], sr[work.long()] = cp[torch.tensor(ins)], sp[torch.tensor(ins)]
        d = {}
        for r in range(N):
            p1 = K.kda_decode_in_place(x[r::N].contiguous(), w, cr, sr, work)
            o = torch.tensor(outs[r::N]).long()
            d[f"part{r}"], d[f"ssm{r}"] = _rel(part[r::N], p1), _rel(sc[o], sr[work.long()])
            assert ST.bits_equal(cc[o], cr[work.long()]), r
    rest = [s for s in range(S) if s not in set(outs)]
    print("KDATRI", rank, d, flush=True)
    assert max(d.values()) <= 1e-5, d
    assert ST.bits_equal(cc[rest], cp[rest]) and ST.bits_equal(sc[rest], sp[rest])


@pytest.mark.parametrize("dead", [(), (1, 6)])
def test_chain3_is_the_first_three_rows_of_chain4(dead):
    """8 requests: rows 3 i + r of the 3-row kernel bit for bit rows 4 i + r of the served 4-row kernel at 32 rows
    (partials, conv taps and states); dead requests on scratch slot 0 change no live one."""
    P, S = B // N, 5 * (B // N) + 1
    ST, w, x4, cp, sp = _setup(3, S, 4 * P)
    ins = [1 + 5 * i for i in range(P)]
    o4 = [ins[i] + 1 + r for i in range(P) for r in range(4)]
    pick = [4 * i + r for i in range(P) for r in range(N)]
    live = [i for i in range(P) if i not in dead]
    x3 = x4[pick].contiguous()
    s3 = torch.tensor([0 if b // N in dead else ins[b // N] for b in range(B)], dtype=torch.int32)
    o3 = torch.tensor([0 if b // N in dead else o4[pick[b]] for b in range(B)], dtype=torch.int32)
    with torch.no_grad():
        c4, m4, c3, m3 = cp.clone(), sp.clone(), cp.clone(), sp.clone()
        p4 = K.kda_decode_in_place_chain(x4, w, c4, m4, torch.tensor([ins[b // 4] for b in range(4 * P)],
                                                                     dtype=torch.int32),
                                         torch.tensor(o4, dtype=torch.int32), 4)
        p3 = K.kda_decode_in_place_chain(x3, w, c3, m3, s3, o3, N)
    rows = [N * i + r for i in live for r in range(N)]
    o = [int(o3[b]) for b in rows]
    assert ST.bits_equal(c3[o], c4[o]) and ST.bits_equal(m3[o], m4[o])
    assert ST.bits_equal(p3[rows], p4[pick][rows]), _rel(p3[rows], p4[pick][rows])
