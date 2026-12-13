"""CPU pre-check of the native kv_shards 2 sharded QSA (ops/qsa_sharded.py `configure(2)`, PD_PREFILL_4C's attention
TP4): run as its own process (the shard count is process-global), by tests/test_qsa_sharded_ks2.py.

    python -m merlin.serving.qwen3_8_flash_next.neuron.tests.ks2_cpu_check

1. The prefill-chunk cases of tests/test_qsa_sharded.py (2 shard threads per KV head, select "torch", torch
   attention) against the unsharded reference ops, imported after `configure(2)` (the file's cache filler and
   decode-set decoder hard-code 4 shards; they are redefined with 8 x KV_SHARDS).
2. K_B's kv_shards 2 padding (`ks2_pad_candidates`): K_A's 4-shard gid formula at s in {0, 1} maps onto the true
   2-shard gids (`_gid4_to_true` == `local_group_ids`) in the same order, and `count_threshold` (bit-exact to the
   counting kernels) gives the same (thr, on, G*) and per-shard quotas on the 2 real shards' candidates as on the
   padded 4-shard form K_B reads.
3. The fused front kernels' tie tags at kv_shards 2 ("front_tags"): K_A / K_C build masked values with the 4-shard gid
   (`ka_gids`), so a score of exactly 0 gets -gid4 * 1e-30, not -gid * 1e-30 (j185's K_A self-test failure on the
   all-<=0 rows); both shards' selection masks with those tags equal the true-tag masks (`select_count`'s formula,
   2 shards, real all-gather) on `front_test_scores` / `front_test_positions` and on random scores with exact zeros.
Prints one JSON line; exit 0 iff every case passes.
"""

from __future__ import annotations

import json
import sys


def _kb_pad_cases(SH, Q, torch) -> list:
    res = []
    lg = torch.arange(1 << 15)
    for s in (0, 1):
        g4 = (lg // 8) * 32 + 8 * s + lg % 8                              # K_A's formula (4 shards) at shard s
        true = SH.local_group_ids(lg.numel(), torch.tensor([s]), "cpu")
        assert torch.equal(SH._gid4_to_true(g4.to(torch.float32)).long(), true), s
    both4 = torch.cat([(lg // 8) * 32 + 8 * s + lg % 8 for s in (0, 1)]).to(torch.float32)
    o4, ot = torch.argsort(both4), torch.argsort(SH._gid4_to_true(both4))
    assert torch.equal(o4, ot), "gid remap is not order-preserving"
    res.append(dict(case="gid_remap", ok=True))
    K = SH.K_SEL
    for t in range(24):
        g = torch.Generator().manual_seed(900 + t)
        T = 64
        half = T // 2
        vals = torch.randint(-40, 40, (2, half, K), generator=g).to(torch.float32)  # ties on purpose
        if t % 4 == 0:  # rows with < 512 visible groups (`on` false)
            vals[:, :8, 200:] = Q._NEG
        gid4 = torch.stack([((torch.randperm(1 << 13, generator=g)[:K] // 8) * 32 + 8 * s
                             + torch.randperm(1 << 13, generator=g)[:K] % 8).to(torch.float32).expand(half, K)
                            for s in (0, 1)])
        cand_all = torch.stack([vals, gid4], dim=1).reshape(2 * T, K)    # [shard][values | gids][T / 2][512]
        padded = SH.ks2_pad_candidates(cand_all).view(4, 2, half, K)
        real_v = vals.permute(1, 0, 2).reshape(1, half, 2 * K)
        real_g = SH._gid4_to_true(gid4).permute(1, 0, 2).reshape(1, half, 2 * K)
        pad_v = padded[:, 0].permute(1, 0, 2).reshape(1, half, 4 * K)
        pad_g = padded[:, 1].permute(1, 0, 2).reshape(1, half, 4 * K)
        a, b = SH.count_threshold(real_v, real_g, 16), SH.count_threshold(pad_v, pad_g, 16)
        assert all(torch.equal(x, y) for x, y in zip(a, b)), t
        thr, on, gs = a

        def quotas(v, gg, n):  # selected per shard: above thr, or tied with gid <= G* (0 when not on)
            sel = ((v > thr) | ((v == thr) & (gg <= gs))) & on
            return sel.view(1, half, n, K).sum(-1)
        qa, qb = quotas(real_v, real_g, 2), quotas(pad_v, pad_g, 4)
        assert torch.equal(qa, qb[..., :2]) and not qb[..., 2:].any(), t
    res.append(dict(case="kb_pad", args="24 random K_A cand sets, ties, off rows", ok=True))
    return res


def _front_tag_cases(SH, Q, torch) -> list:
    T, NL = 512, 16384                                                    # front_self_test's rows at 131k
    pos = SH.front_test_positions(T, NL).view(1, T)
    g = torch.Generator().manual_seed(48)
    rand = torch.randn(2, 1, T, NL, generator=g).clamp_max(0.0)          # about half exact zeros
    rand[:, :, ::3] = torch.randn(2, 1, (T + 2) // 3, NL, generator=g)   # and mixed rows
    sets = [("front_test_scores", [SH.front_test_scores(T, NL, torch.tensor([float(T + 17 * s)])) for s in (0, 1)]),
            ("relu_zeros", [rand[0], rand[1]])]
    res = []
    for name, sc in sets:
        out = {}
        for tags in (False, True):
            ms, lvs, lgs = [], [], []
            for s in (0, 1):
                st = torch.tensor([s])
                m = SH._masked_values(sc[s], pos, st, kernel_tags=tags)
                lv, lg = SH._local_candidates(m, st, SH._topk_stable_vi32)
                ms.append(m), lvs.append(lv), lgs.append(lg)
            thr, on, gs = SH.count_threshold(torch.cat(lvs, -1), torch.cat(lgs, -1), SH._gid_bits(NL))
            out[tags] = (ms, [SH._mask_from(ms[s], thr, on, Q._count((lvs[s] == thr) & on & (lgs[s] <= gs)))
                              for s in (0, 1)])
        differ = sum(int((a.view(torch.int32) != b.view(torch.int32)).any(-1).sum())
                     for a, b in zip(out[False][0], out[True][0]))
        assert differ > 0, f"{name}: the tags never differ (check not sensitive)"
        for s in (0, 1):
            assert torch.equal(out[False][1][s], out[True][1][s]), f"{name}: shard {s} selection differs"
        res.append(dict(case="front_tags", args=f"{name}, T {T}, NL {NL}", rows_with_other_values=differ, ok=True))
    return res


def main() -> int:
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    SH.configure(2)
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_sharded as T

    S = SH.KV_SHARDS
    assert (S, T.S, T.TP) == (2, 2, 4), (S, T.S, T.TP)
    w = T.random_qsa_weights()
    W = {"w": w, "ranks": [Q.shard_qsa_weights(w, r, T.TP) for r in range(S)], "tab": Q.make_rope_table(262144 + 2048)}
    cases = [(2048, 0, 1500, 2048), (2048, 1001, 500, 512), (16384, 9001, 100, 128), (16384, 4000, 256, 256),
             (16384, 15872, 512, 512), (65536, 40960, 512, 512)]
    res = []
    for args in cases:
        try:
            T.test_prefill_chunk(W, *args)
            res.append(dict(case="prefill", args=str(args), ok=True))
        except Exception as e:  # noqa: BLE001
            res.append(dict(case="prefill", args=str(args), ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))
    try:
        res += _kb_pad_cases(SH, Q, torch)
    except Exception as e:  # noqa: BLE001
        res.append(dict(case="kb_pad", ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))
    try:
        res += _front_tag_cases(SH, Q, torch)
    except Exception as e:  # noqa: BLE001
        res.append(dict(case="front_tags", ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))
    ok = all(r["ok"] for r in res)
    print(json.dumps(dict(kv_shards=S, tp=T.TP, ok=ok, cases=res)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
