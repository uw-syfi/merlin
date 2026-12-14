"""CPU pre-check of PD_DECODE_8C's sharded decode (plan 56 Stage 0): kv_shards 2 with the SINK block, MTP k = 2 verify
rows. Runs as its own process (`qsa_sharded.configure` is process-global), by tests/test_pd_decode.py.

    python -m merlin.serving.qwen3_8_flash_next.neuron.tests.pd_decode_cpu_check

1. L3 decode: B requests x 3 verify rows (positions p, p + 1, p + 2, the request's block table on each row: the
   engine's MTP verify step) through the sharded front / back (2 shard threads of one KV head, select "torch") against
   the unsharded `qsa.qsa_decode` on the same rows (the unsharded MTP path), raw-key rings of width 8
   (ring_width(2)): identical selections as global token sets (up to exact ties at the 512th value), y within the
   harness tolerance; owner-only writes (unowned blocks >= 2 untouched), the NULL block never written (all zero) and
   the SINK block the only target of discarded writes; padded rows (all-SINK block table, position 0) included.
2. select_masked4 at kv_shards 2 (the decode kernels' selection: generalized gid / open-group formulas) on the masked
   values (`_mask4`, what the NKI scores kernel emits) with the stable int32 top-k and the counting threshold through
   the kernel launch's padding (`count_pad`: 1,024 -> 2,048 candidates, 24 -> 32 rows) equals select_count3's
   selection (explicit gid table, no index formulas) on the same rows, per row as global token sets.
3. count padding: `count_threshold` on `count_pad`-padded rows equals it on the unpadded rows (thr, on, G*) bit for
   bit; `radix_launch_rows` / `count_launch_rows`.
Prints one JSON line; exit 0 iff every case passes.
"""

from __future__ import annotations

import json
import sys
import traceback


def main() -> int:
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    SH.configure(2, sink=True)
    from merlin.serving.qwen3_8_flash_next.neuron.tests import qsa_harness as H
    from merlin.serving.qwen3_8_flash_next.neuron.tests import test_qsa_sharded as T

    S, R = SH.KV_SHARDS, Q.ring_width(2)
    assert (S, T.S, T.TP, SH.SINK_BLOCK, R) == (2, 2, 4, 1, 8), (S, T.S, T.TP, SH.SINK_BLOCK, R)
    w = T.random_qsa_weights()
    W = {"w": w, "ranks": [Q.shard_qsa_weights(w, r, T.TP) for r in range(S)], "tab": Q.make_rope_table(262144 + 2048)}
    res = []

    class Setup8(T.Setup):
        """test_qsa_sharded.Setup with raw-key rings of width 8 and local ids from 2 (NULL 0, SINK 1 unowned)."""

        def __init__(self, W, C, ctx_lens, seed=0):
            self.C, self.tab = C, W["tab"]
            g = torch.Generator().manual_seed(seed)
            nlog = C // Q.BLOCK_SIZE
            n = len(ctx_lens)
            self.gcache = Q.new_cache(n * nlog + 1 + T.SPARE, 1, ring=R)
            self.gbt = (torch.randperm(n * nlog, generator=g) + 1).view(n, nlog).to(torch.int32)
            nloc = nlog // S
            self.lcache = [Q.new_cache(n * nloc + 2 + T.SPARE, 1, ring=R) for _ in range(S)]
            self.lbt = [(torch.randperm(n * nloc, generator=g) + 2 + T.SPARE).view(n, nloc).to(torch.int32)
                        for _ in range(S)]
            for r, L in enumerate(ctx_lens):
                self._fill(r, L, g, W["w"])
            self.lcache0 = [{k: v.clone() for k, v in c.items()} for c in self.lcache]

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
            for name, val in (("k", k), ("v", v)):
                self.gcache[name].view(-1, *self.gcache[name].shape[2:])[gs] = val
            ring = pos >= ng * 4
            self.gcache["raw"].view(-1, 128)[self.gbt[r].long()[pos[ring] // 32] * R + pos[ring] % R] = raw[ring]
            gg = torch.arange(ng)
            self.gcache["comp"].view(-1, 128)[self.gbt[r].long()[gg // 8] * 8 + gg % 8] = comp
            j = pos // 32
            for s in range(S):
                m = (j % S) == s
                ls = self.lbt[s][r].long()[(j[m] // S)] * 32 + pos[m] % 32
                for name, val in (("k", k), ("v", v)):
                    self.lcache[s][name].view(-1, *self.lcache[s][name].shape[2:])[ls] = val[m]
                mr = m & ring
                self.lcache[s]["raw"].view(-1, 128)[self.lbt[s][r].long()[j[mr] // S] * R + pos[mr] % R] = raw[mr]
                jm = (gg // 8) % S == s
                lgi = (gg[jm] // (8 * S)) * 8 + gg[jm] % 8
                self.lcache[s]["comp"].view(-1, 128)[self.lbt[s][r].long()[lgi // 8] * 8 + lgi % 8] = comp[jm]

    def l3_case(C, ctx, n_pad=0, select="torch"):
        st = Setup8(W, C, ctx, seed=C + len(ctx))
        L = 3
        B = len(ctx)
        pos = torch.tensor([p + j for p in ctx for j in range(L)] + [0] * (L * n_pad))
        n_real = B * L
        x = H.make_x(n_real + L * n_pad, seed=C + 11)
        gbt = st.gbt.repeat_interleave(L, 0)
        gbt = torch.cat([gbt, torch.zeros(L * n_pad, gbt.shape[1], dtype=gbt.dtype)], 0)
        outs_u = []
        for r in range(S):
            cache = {k: v.clone() for k, v in st.gcache.items()}
            outs_u.append(Q.qsa_decode(x, W["ranks"][r], cache, st.tab, pos, gbt, attn_impl="torch_sparse",
                                       select_impl="torch", scores_impl="torch", debug=True))
            st.gcache_after = cache

        def shard(s, ag, rs):
            shv = torch.tensor([s])
            lbt = st.lbt[s].repeat_interleave(L, 0)
            lbt = torch.cat([lbt, torch.full((L * n_pad, lbt.shape[1]), SH.SINK_BLOCK, dtype=lbt.dtype)], 0)
            q, gate, groups, valid = SH.decode_front(x, W["ranks"][s], st.lcache[s], st.tab, pos, lbt, shv, ag=ag,
                                                     gid_tab=SH.gid_table(T.GID_N, s), select_impl=select)
            y = SH.decode_back(q, gate, groups, valid, st.lcache[s], pos, lbt, shv, W["ranks"][s]["o_proj"], ag=ag,
                               rs=rs)
            return y, groups, valid

        rr = T.run_shards(shard)
        sets = ([set(range(int(p) + 1)) for p in pos] if SH.dense(C)
                else T._decode_sets([r[1] for r in rr], [r[2] for r in rr]))
        T._compare(outs_u, rr, pos[:n_real], n_real, sets, f"L3 decode C={C} ctx={ctx}")
        # writes: unowned blocks >= 2 untouched, NULL all zero, every owned row = the unsharded cache's
        for s in range(S):
            c, c0 = st.lcache[s], st.lcache0[s]
            owned = set(st.lbt[s].reshape(-1).tolist())
            for name in ("k", "v", "raw", "comp"):
                assert not c[name][Q.NULL_BLOCK].any(), f"shard {s} wrote the NULL block ({name})"
                for blk in range(2, c[name].shape[0]):
                    if blk not in owned:
                        assert torch.equal(c[name][blk], c0[name][blk]), f"shard {s} wrote unowned block {blk}"
            for r, p0 in enumerate(ctx):
                for p in range(p0, p0 + L):
                    j = p // 32
                    if j % S != s:
                        continue
                    lb, gb = int(st.lbt[s][r, j // S]), int(st.gbt[r, j])
                    for name in ("k", "v"):
                        assert torch.equal(c[name][lb, p % 32], st.gcache_after[name][gb, p % 32]), (s, p, name)
                    assert torch.equal(c["raw"][lb], st.gcache_after["raw"][gb]), (s, p, "raw ring")
                    g = p // 4
                    if p % 4 == 3:  # completed group: compressed key = the unsharded one
                        assert torch.equal(c["comp"][lb, g % 8], st.gcache_after["comp"][gb, g % 8]), (s, p, "comp")
        return sets

    for C, ctx, n_pad in [(2048, [5, 1031, 2040], 1), (16384, [9003, 16000, 2047, 12345], 0),
                          (16384, [9001, 15999, 4094, 12347, 7, 8190, 3333, 16000], 0),
                          (16384, [9002, 13001, 4093, 5000, 811], 3)]:
        try:
            l3_case(C, ctx, n_pad)
            res.append(dict(case="l3_decode", C=C, B=len(ctx), pad=n_pad, ok=True))
        except Exception as e:  # noqa: BLE001
            res.append(dict(case="l3_decode", C=C, B=len(ctx), pad=n_pad, ok=False,
                            err=f"{type(e).__name__}: {str(e)[:300]} {traceback.format_exc()[-600:]}"))

    # 2. select_masked4 (generalized to kv_shards 2) == select_count4 on the same rows, counting through count_pad
    # (B8: 24 verify rows -> 32; B10: 30 -> 32)
    for n_rows in (24, 30):
        try:
            g = torch.Generator().manual_seed(77)
            C = 65536
            NL = C // (Q.RATIO * S)
            rows = n_rows
            pos = torch.tensor([C - 1 - (r * 1931) % 30000 for r in range(rows)])
            pos[:6] = torch.tensor([0, 7, 4 * 1023 + 3, 4 * 1024 + 2, 4 * 1025 + 1, 2047 * 4])
            glob = (torch.randint(-30, 30, (rows, 2 * NL), generator=g).to(torch.float32) / 4)  # exact ties
            glob[3, 100:400] = 0.0

            def count_padded(cv, cg, bits):
                B_, Tq, N = cv.shape
                v, gg = SH.count_pad(cv.reshape(-1, N), cg.reshape(-1, N), SH.count_launch_rows(B_ * Tq))
                thr, on, gs = SH.count_threshold(v[:, None], gg[:, None], bits)
                n = B_ * Tq
                return thr[:n].view(B_, Tq, 1), on[:n].view(B_, Tq, 1), gs[:n].view(B_, Tq, 1)

            def shard(s, ag, rs):
                shv = torch.tensor([s])
                gid = SH.local_group_ids(NL, shv, "cpu")
                sc = glob[:, gid][:, None, :]                                    # [rows, 1, NL] this shard's groups
                masked = SH._mask4(sc, pos.view(-1, 1), gid.to(torch.float32))
                a = SH.select_masked4(masked, pos.view(-1, 1), shv, SH._topk_stable_vi32, ag, count_padded)
                b = SH.select_count3(sc, pos.view(-1, 1), shv, gid.to(torch.float32), SH._topk_stable_vi32, ag,
                                     SH.count_threshold)
                return a, b

            rr = T.run_shards(shard)
            sa = T._decode_sets([r[0][0] for r in rr], [r[0][1] for r in rr])
            sb = T._decode_sets([r[1][0] for r in rr], [r[1][1] for r in rr])
            bad = [i for i in range(rows) if sa[i] != sb[i]]
            assert not bad, f"rows {bad[:5]} differ: {sorted(sa[bad[0]] ^ sb[bad[0]])[:12]}"
            for i in range(rows):  # min(visible, 512) whole groups + the open group's causal tail
                p1 = int(pos[i]) + 1
                assert len(sa[i]) == 4 * min(p1 // 4, 512) + p1 % 4, (i, len(sa[i]), p1)
            res.append(dict(case="select_masked4_ks2", rows=rows, ok=True))
        except Exception as e:  # noqa: BLE001
            res.append(dict(case="select_masked4_ks2", rows=n_rows, ok=False,
                            err=f"{type(e).__name__}: {str(e)[:300]} {traceback.format_exc()[-600:]}"))

    # 3. count padding is exact; launch row counts
    try:
        g = torch.Generator().manual_seed(5)
        for n in (1, 3, 8, 10, 12, 24, 30, 32):
            v = torch.randint(-50, 50, (n, 1024), generator=g).to(torch.float32)
            v[0, 600:] = Q._NEG                                              # < 512 visible: on false
            gid = torch.stack([torch.randperm(1 << 15, generator=g)[:1024] for _ in range(n)]).to(torch.float32)
            want = SH.count_threshold(v[:, None], gid[:, None], 17)
            vp, gp = SH.count_pad(v, gid, SH.count_launch_rows(n))
            assert vp.shape == (SH.count_launch_rows(n), 2048), vp.shape
            got = SH.count_threshold(vp[:, None], gp[:, None], 17)
            for a, b in zip(want, got):
                assert torch.equal(a, b[:n]), n
        assert [SH.count_launch_rows(n) for n in (1, 2, 3, 8, 10, 12, 24, 30, 32)] == [2, 2, 4, 8, 16, 16, 32, 32, 32]
        assert [SH.radix_launch_rows(n) for n in (4, 8, 12, 16, 24, 32, 40)] == [4, 8, 12, 16, 32, 32, 48]
        res.append(dict(case="count_pad", ok=True))
    except Exception as e:  # noqa: BLE001
        res.append(dict(case="count_pad", ok=False, err=f"{type(e).__name__}: {str(e)[:300]}"))

    ok = all(r["ok"] for r in res)
    print(json.dumps(dict(kv_shards=S, sink=SH.SINK_BLOCK, ok=ok, cases=res)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
