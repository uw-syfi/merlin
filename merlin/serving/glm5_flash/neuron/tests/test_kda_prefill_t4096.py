"""CPU test (no device) for round 13's prefill chunk 4096 (round 12's test, kept): the KDA prefill at the served bucket
T 4096 under the NKI CPU simulator (NKI_SIMULATOR=1). One production `kda.kda_prefill` call at T 4096 (two token blocks
of BLOCK_HT // Hl = 2048 rows at tp 8, the state handed from block to block in the graph) against two chained T 2048
calls (round 11's chunking: the first call's new conv / ssm state feeds the second), on a real layer-4 TP shard with a
non-zero incoming conv and ssm, at n_valid 4096 (full) and 3000 (the padding starts inside the second token block): the
partial over the valid rows, the new ssm and the new conv agree (rel <= 1e-4; bitwise recorded), and the partial is
fp32 (round 13: the o_proj product kept fp32 at the source). One JSON row per case in logs/kda/prefill_nki.jsonl (or
$GLM_KDA_PREFILL_ROWS).

    python3 -m pytest -q glmflash/neuron/tests/test_kda_prefill_t4096.py   (run the NKI simulator from a /tmp cwd)
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import kda as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_kda_prefill_nki import _record, _rel, block_inputs, checkpoint, state  # noqa: E402


@pytest.mark.parametrize("nv", [4096, 3000])
def test_t4096_call_matches_two_chained_t2048_calls(nv):
    assert K.BLOCK_HT // 8 == 2048  # tp 8: T 4096 runs as two token blocks of 2048 rows
    w = K.shard_kda(checkpoint(), 4, 0, 8)
    x = block_inputs(checkpoint(), 4, 4096, seed=4096 + nv)
    conv, ssm = state(8, 12)
    n = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    o, c, s = K.kda_prefill(x, w, conv, ssm, n(nv))  # the round-13 chunk: one call
    oa, ca, sa = K.kda_prefill(x[:2048], w, conv, ssm, n(min(nv, 2048)))  # round 11: two chunks, the state carried
    ob, cb, sb = K.kda_prefill(x[2048:], w, ca, sa, n(nv - 2048))
    chained = torch.cat([oa, ob])
    finite = all(bool(t.isfinite().all()) for t in (o, c, s))
    e = dict(out=_rel(o[:nv].float(), chained[:nv].float()), ssm=_rel(s, sb), conv=_rel(c.float(), cb.float()))
    bitwise = dict(out=bool(torch.equal(o[:nv], chained[:nv])), ssm=bool(torch.equal(s, sb)),
                   conv=bool(torch.equal(c, cb)))
    ok = finite and max(e.values()) <= 1e-4
    _record(dict(kind="t4096_vs_2x2048", n_valid=nv, rel_err=e, bitwise=bitwise, finite=finite, ok=ok))
    assert o.shape == (4096, 4096) and o.dtype == torch.float32 and finite  # the fp32 o_proj partial
    assert max(e.values()) <= 1e-4, (e, bitwise)
