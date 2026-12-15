"""CPU self-check of the probe's kv_shards = 2 rebinding (synth._patch_kv_shards): the sharded QSA ops with each KV
head split over 2 ranks (TP4) against the unsharded reference ops, on the sharded-QSA CPU test cases.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip.cpu_check [--ks 2]

Runs tests/test_qsa_sharded.py's prefill-chunk and decode-row cases (2 shard threads, select "torch", torch
attention) after the rebinding (B = 1 uses [44] instead of the file's [40], whose extra check names shards 2 and 3). That test file's cache filler and decode-set decoder hard-code 4 shards (32 = 8
groups per block x 4); they are redefined here with 8 x KV_SHARDS. Prints one JSON line; exit 0 iff every case passes.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, default=2)
    a = ap.parse_args()
    import torch

    from . import synth

    if a.ks != 4:
        synth._patch_kv_shards(a.ks)
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_sharded as T

    S = SH.KV_SHARDS
    assert T.S == S and T.TP == 2 * S, (T.S, T.TP, S)
    span = SH.GPB * S  # global groups per super-block of S blocks

    def _fill(self, r, L, g, w):
        if L == 0:
            return
        k = torch.randn(L, 1, 256, generator=g).to(torch.bfloat16)
        v = torch.randn(L, 1, 256, generator=g).to(torch.bfloat16)
        raw = (torch.randn(L, 128, generator=g) * 2).to(torch.bfloat16)
        ng = L // 4
        cos, sin = Q.rope_lookup(self.tab, torch.arange(ng) * 4)
        comp = Q.indexer_compress(raw[: ng * 4].view(ng, 4, 128), cos, sin, w["idx_k_ln"])
        pos = torch.arange(L)
        gs = self.gbt[r].long()[pos // 32] * 32 + pos % 32
        for name, val in (("k", k), ("v", v), ("raw", raw)):
            self.gcache[name].view(-1, *self.gcache[name].shape[2:])[gs] = val
        gg = torch.arange(ng)
        self.gcache["comp"].view(-1, 128)[self.gbt[r].long()[gg // 8] * 8 + gg % 8] = comp
        j = pos // 32
        for s in range(S):
            m = (j % S) == s
            ls = self.lbt[s][r].long()[(j[m] // S)] * 32 + pos[m] % 32
            for name, val in (("k", k), ("v", v), ("raw", raw)):
                self.lcache[s][name].view(-1, *self.lcache[s][name].shape[2:])[ls] = val[m]
            jm = (gg // 8) % S == s
            lgi = (gg[jm] // span) * 8 + gg[jm] % 8
            self.lcache[s]["comp"].view(-1, 128)[self.lbt[s][r].long()[lgi // 8] * 8 + lgi % 8] = comp[jm]

    def _decode_sets(groups_s, valid_s):
        out = None
        for s in range(S):
            gr, va = groups_s[s].reshape(-1, groups_s[s].shape[-1]).long(), valid_s[s].reshape(-1, valid_s[s].shape[-1])
            gid = (gr // 8) * span + s * 8 + gr % 8
            toks = (gid[..., None] * 4 + torch.arange(4)).reshape(gr.shape[0], -1)
            rows = [set(t[v].tolist()) for t, v in zip(toks, va)]
            out = rows if out is None else [x | y for x, y in zip(out, rows)]
        return out

    T.Setup._fill = _fill
    T._decode_sets = _decode_sets
    w = T.random_qsa_weights()
    W = {"w": w, "ranks": [Q.shard_qsa_weights(w, r, T.TP) for r in range(S)], "tab": Q.make_rope_table(262144 + 2048)}
    cases = [("prefill", (2048, 0, 1500, 2048)), ("prefill", (2048, 1001, 500, 512)),
             ("prefill", (16384, 9001, 100, 128)), ("prefill", (16384, 4000, 256, 256)),
             ("decode", (2048, [5, 1031, 2040])), ("decode", (16384, [44])), ("decode", (16384, [15001])),
             ("decode", (16384, [9003, 16000, 2047, 12345])), ("decode", (16384, [9003, 16000, 4100])),
             ("decode", (16384, [16000] * 8))]
    res = []
    for kind, args in cases:
        try:
            if kind == "prefill":
                T.test_prefill_chunk(W, *args)
            else:
                T.test_decode_rows(W, *args)
            res.append(dict(case=kind, args=str(args), ok=True))
        except Exception as e:  # noqa: BLE001
            res.append(dict(case=kind, args=str(args), ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))
    # the count kernel's padding (synth: KV_SHARDS * 512 candidates padded to 2,048 with masked values and gids past
    # every real gid) leaves (thr, on, G*) unchanged: count_threshold (bit-exact to the NKI kernel) on both forms
    try:
        for t in range(60):
            B, gb = (1, 4, 8)[t % 3], SH.NKI_GID_BITS[(t // 3) % 4]
            cv, cg = T._cands(B, gb, seed=500 + t, ties=t % 3 != 0, sparse_rows=t % 4 == 0)
            pad = 2048 - cv.shape[-1]
            cvp = torch.cat([cv, torch.full((*cv.shape[:-1], pad), Q._NEG)], -1)
            cgp = torch.cat([cg, torch.full((*cg.shape[:-1], pad), SH._GID_BIG)], -1)
            x, y = SH.count_threshold(cv, cg, gb), SH.count_threshold(cvp, cgp, gb)
            assert all(torch.equal(u, v) for u, v in zip(x, y)), (t, B, gb)
        res.append(dict(case="count_pad", args=f"{cv.shape[-1]} -> 2048", ok=True))
    except Exception as e:  # noqa: BLE001
        res.append(dict(case="count_pad", ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))
    ok = all(r["ok"] for r in res)
    print(json.dumps(dict(kv_shards=S, tp=T.TP, ok=ok, cases=res)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
