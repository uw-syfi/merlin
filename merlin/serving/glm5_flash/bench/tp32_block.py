"""Decode layer blocks of a 32-rank pool, for bench/tp32_gate.py's cases v1 / v2 / v3 (its docstring has the question and
the SIMULATED results). Shapes and compile only: traced on meta tensors, no numerics, never run on a device.

variant 1  replicated streams [M, 4, D]: TP32 KDA (Hl 2) on all M rows, sums inside the mHC kernels, 1/32-slice MoE.
variant 2  streams by rows (ceil(M / 32) per rank): the served mHC kernel, AG / RS over the 32 ranks at every site.
variant 3  variant 2's MoE and streams with today's TP8 KDA (4 groups of M / 4 rows; AG / RS over 8 at the attention).
DSA (every variant): the CP-8 arena site on the group's B = 8 or 16 rows (the prefill pool's stripe).
pipe: `tp32_slice.slice32_body`'s; 7: the item-local kernel, its item tables given (no router); 9: no MoE; 10: the router
alone. The router: fp32 logits of all M rows, exact top 8, the distinct experts as the items (NI static: the caller's bound).
"""

import torch
import torch.nn.functional as F

D = 4096
EPS = 1e-5


def case(t, kda_w, pools, hc, dsa_w, G, var, pat, a):
    import nki
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from ..neuron.ops import dsa, kda, kda_hl2, mhc
    from ..neuron.ops import mhc_l64_nki as ML
    from . import tp32_mhc
    from .tp32_slice import ROWB32, TL, make, slice32_loc_tkg, sum_parts

    M, NI, pipe, C, sp = (*a, *(32, 122, 1, 262144, 4)[len(a):])  # sp: verify rows per request (k + 1)
    f32, i32 = torch.float32, torch.int32
    W, T8 = dist.group.WORLD, G[8]
    MW = (M + 31) // 32 * 32  # rows of a world gather (padded)
    R = MW // 32
    MT = (M // 4 + 7) // 8 * 8  # the DSA group's rows
    if var == 1:
        nb = -(-M // 32)
        N1 = M // nb
        assert M % nb == 0, M
        NE = N1 if N1 <= 16 else N1 // 2
        tp32_mhc.allow_rows(N1)
        ML.GATHER_WORLD = 32
        ML.pre_norm_z_kernel(), ML.gather_kernels(32)
    kda_hl2.ip_kernel()
    if "D" in pat:
        dsa.ARENA_CP = 8
        dsa.set_cp_fuse(4, rows=((8, 4), (16, 4)), world=32)
    ks = wrap_nki(nki.jit(make(pipe % 9)))
    ag = lambda x, g: fc.all_gather_tensor(x.contiguous(), 0, g)  # noqa: E731
    rs = lambda x, g: fc.reduce_scatter_tensor(x.contiguous(), "sum", 0, g)  # noqa: E731

    def pad(x, n):
        return x if x.shape[0] == n else torch.cat([x, x.new_zeros(n - x.shape[0], *x.shape[1:])])

    kl = wrap_nki(nki.jit(slice32_loc_tkg))

    def moe(h, w):  # h [M, D] -> partial [M, D]
        if pipe == 7:
            return sum_parts(kl[2](h.contiguous(), *(w[k] for k in ("tab", "ids", "gm", "gt", "af"))), h.shape[0])
        if pipe == 9:
            return h.float() * 0.5
        sc = torch.sigmoid(F.linear(h.float(), w["gate"].float()))
        _, idx = torch.topk(sc + w["bias"], 8, dim=-1)
        v = sc.gather(1, idx)
        v = v / (v.sum(-1, keepdim=True) + 1e-20) * 2.5
        aff = torch.zeros_like(sc).scatter(1, idx, v)
        _, ids = torch.topk((aff > 0).float().sum(0), NI - 2)  # the distinct experts first
        ids = torch.cat([ids.to(i32), torch.arange(288, 290, dtype=i32, device=h.device)])
        sh = (1.0 - torch.arange(2, dtype=f32, device=h.device)).expand(h.shape[0], 2)
        af = torch.cat([aff.index_select(1, ids[:-2].long()), sh], 1)
        if pipe == 10:
            return h.float() * af.sum() + ids.sum()
        parts = ks[2](h.contiguous(), w["tab"], ids.view(1, NI), af.contiguous())
        return sum_parts(parts, h.shape[0])

    def kda_(h, w, p, sl):  # <= 32 rows per call
        n = h.shape[0]
        sl = sl[:n]
        k = kda_hl2.ip_kernel()[2]
        if var == 3:
            return kda.kda_decode_in_place(h, w, *p, sl)
        st = 32 if n <= 32 else n // 2
        return torch.cat([kda.sum_parts(k(*kda.decode_fused_args(h[i:i + st], w, *p, sl[i:i + st]))[0])
                          for i in range(0, n, st)])

    def dsa_(h, w, p, sl):
        z = sl[:MT]
        lat, ik, ig, pk = p
        return dsa.arena_forward(h.view(MT, 1, D), w, lat, pk, ik, ig, z, z * 0 + dsa.ARENA_PAGE * 8, z, z * 0 + 1, C, n=4,
                                 coll=(lambda x: ag(x, T8), lambda x: rs(x, T8))).view(MT, D)

    def block1(s, ws, ps, sl):
        def bnd(y, s, cf, w, nw):
            o = [ML.gpost_pre_norm_z(y[i:i + N1], s[i:i + N1], cf[:, i:i + N1], w, nw, 32) for i in range(0, M, N1)]
            return torch.cat([x[0] for x in o]), torch.cat([x[1] for x in o]), torch.cat([x[2] for x in o], 1)

        o = [ML.pre_norm_z(s[i:i + NE], ws[0]["hc"], ws[0]["nw"]) for i in range(0, M, NE)]  # the entry takes <= 16 rows
        h, cf = torch.cat([x[0] for x in o]), torch.cat([x[1] for x in o], 1)
        for i, (k, w, p) in enumerate(zip(pat, ws, ps)):
            if k == "D":
                y = pad(dsa_(pad(h[:M // 4], MT), w["attn"], p, sl)[:M // 4], M)
            else:
                y = kda_(h, w["attn"], p, sl)
            s, h, cf = bnd(y, s, cf, w["hc2"], w["nw2"])
            y = moe(h, w)
            if i + 1 < len(pat):
                s, h, cf = bnd(y, s, cf, ws[i + 1]["hc"], ws[i + 1]["nw"])
        return torch.cat([ML.gpost(y[i:i + N1], s[i:i + N1], cf[:, i:i + N1], 32) for i in range(0, M, N1)])

    def block2(s, ws, ps, sl):
        h, cf = mhc.hc_pre_norm(s, ws[0]["hc"], ws[0]["nw"], EPS, mix_dtype="bf16")
        for i, (k, w, p) in enumerate(zip(pat, ws, ps)):
            if k == "D":
                y = rs(dsa_(pad(ag(h, T8), MT), w["attn"], p, sl)[:8 * R], T8)
            elif var == 3:
                y = rs(kda_(ag(h, T8), w["attn"], p, sl[:8 * R]), T8)
            else:
                y = rs(pad(kda_(ag(h, W)[:M], w["attn"], p, sl), MW), W)
            s, h, cf = mhc.hc_post_pre_norm(y, s, cf, w["hc2"], w["nw2"], EPS, mix_dtype="bf16")
            y = rs(pad(moe(ag(h, W)[:M], w), MW), W)
            if i + 1 < len(pat):
                s, h, cf = mhc.hc_post_pre_norm(y, s, cf, ws[i + 1]["hc"], ws[i + 1]["nw"], EPS, mix_dtype="bf16")
        return mhc.hc_post_cf(y, s, cf)

    def full():
        w, nw = hc()
        w.update(fn=t(24, 4 * D), base=t(24, d=f32), scale=t(3, d=f32))
        return w, nw

    ws, ps = [], []
    for k in pat:
        (h1, n1), (h2, n2) = full(), full()
        ws.append(dict(hc=h1, nw=n1, hc2=h2, nw2=n2, gate=t(288, D), bias=t(288, d=f32),
                       tab=t(290, 128 * ROWB32, d=torch.uint8),
                       ids=t(1, NI, d=i32), gm=t(M, NI * TL), gt=t(NI * TL, M, d=f32), af=t(NI, TL, d=f32),
                       attn=dsa_w(t, 8) if k == "D" else kda_w(8 if var == 3 else 2)))
        NT = 90 * dsa.ARENA_PAGE
        ps.append((t(NT, 512), t(16, dsa.RING, 128), t(16, dsa.RING, 128), t(NT // 4, 128)) if k == "D" else pools(8 if var == 3 else 2))
    return (block1 if var == 1 else block2), (t(M if var == 1 else R, 4, D), ws, ps, t(max(M, MT), d=i32))
