"""Device self-test of the whole-step kernel at the real geometry, run once inside build().

Every rank builds the same seeded global model (cheap to make: random int4 weights in two
layers, one sliding-window and one global, and all-zero int4 weights elsewhere, which leave the
residual stream unchanged), runs ``run`` on its shard, and compares with an FP32 CPU
reference of the same model. On a mismatch it prints both and raises, so the evaluation stops
with a non-zero exit instead of grading a broken kernel.
"""

from __future__ import annotations

import math

TEST_LAYERS = (0, 5)
TOKEN = 123457


def _rms(x, w, eps=1e-6):
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * (1.0 + w.float())


def _rope(x, pos, theta, factor):
    import torch
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    ph = torch.cat([pos / factor * inv] * 2).float()
    rot = torch.cat((-x[..., d // 2:], x[..., :d // 2]), -1)
    return x * ph.cos() + rot * ph.sin()


def _dequant(q, s):
    import torch
    lo = (q & 15).to(torch.int16) - 8
    hi = (q >> 4).to(torch.int16) - 8
    return torch.stack((lo, hi), -1).flatten(-2).float() * s[:, None]


def _model(p, g):
    import torch
    L, H, D, NQ, NK, I, V, C = (p["layers"], p["hidden"], p["head_dim"], p["q_heads"],
                                p["kv_heads"], p["intermediate"], p["vocab"], p["context"])
    bf = torch.bfloat16

    def small(*shape, scale):
        return ((torch.randint(-127, 128, shape, generator=g, dtype=torch.int8).float()
                 * (scale / 127.0)).to(bf))

    v = {"token": torch.tensor(TOKEN % V, dtype=torch.int64),
         "embed": small(V, H, scale=math.sqrt(3.0 / H))}
    for n in ("ln1", "ln2", "ln3", "ln4"):
        v[n] = small(L, H, scale=0.2)
    v["qn"], v["kn"], v["fnorm"] = small(L, D, scale=0.2), small(L, D, scale=0.2), small(H, scale=0.2)
    shapes = {"wq": (NQ * D, H), "wk": (NK * D, H), "wv": (NK * D, H), "wo": (H, NQ * D),
              "wg": (I, H), "wu": (I, H), "wd": (H, I)}
    for n, (rows, cols) in shapes.items():
        q = torch.full((L, rows, cols // 2), 0x88, dtype=torch.uint8)
        for l in TEST_LAYERS:
            q[l] = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.uint8)
        v[n] = q
        v[n + "_scale"] = (torch.rand((L, rows), generator=g) + 0.5) / (4.0 * math.sqrt(cols))
    v["kcache"] = small(L, C, NK, D, scale=1.7)
    v["vcache"] = small(L, C, NK, D, scale=1.7)
    return v


def _reference(p, v):
    """FP32 math of gemma.reference for this model (zero-weight layers are identities)."""
    import torch
    H, D, NQ, NK, C = p["hidden"], p["head_dim"], p["q_heads"], p["kv_heads"], p["context"]
    x = v["embed"][int(v["token"])].float() * math.sqrt(H)
    kw = torch.zeros(p["layers"], NK, D)
    vw = torch.zeros(p["layers"], NK, D)
    for l in TEST_LAYERS:
        W = {n: _dequant(v[n][l], v[n + "_scale"][l]) for n in ("wq", "wk", "wv", "wo", "wg", "wu", "wd")}
        xn = _rms(x, v["ln1"][l])
        q = _rms((W["wq"] @ xn).view(NQ, D), v["qn"][l])
        k = _rms((W["wk"] @ xn).view(NK, D), v["kn"][l])
        val = (W["wv"] @ xn).view(NK, D)
        local = (l + 1) % 6 != 0
        theta, factor = (10_000.0, 1.0) if local else (1_000_000.0, 8.0)
        q, k = _rope(q, float(C), theta, factor), _rope(k, float(C), theta, factor)
        kw[l], vw[l] = k, val
        ks = torch.cat((v["kcache"][l].float(), k[None]), 0)       # [C+1, NK, D]
        vs = torch.cat((v["vcache"][l].float(), val[None]), 0)
        grp = NQ // NK
        out = []
        for h in range(NQ):
            s = (ks[:, h // grp] @ q[h]) / math.sqrt(D)
            out.append(torch.softmax(s, 0) @ vs[:, h // grp])
        x = x + _rms(W["wo"] @ torch.cat(out), v["ln2"][l])
        xn = _rms(x, v["ln3"][l])
        hmid = torch.nn.functional.gelu(W["wg"] @ xn, approximate="tanh") * (W["wu"] @ xn)
        x = x + _rms(W["wd"] @ hmid, v["ln4"][l])
    xn = _rms(x, v["fnorm"])
    logits = torch.cat([(blk.float() @ xn) for blk in v["embed"].split(16384)])
    return logits, kw, vw


def _shard(v, rank, world):
    out = {}
    for n, t in v.items():
        if n in ("wq", "wk", "wv", "wg", "wu") or n in ("wq_scale", "wk_scale", "wv_scale", "wg_scale", "wu_scale"):
            t = t.chunk(world, 1)[rank]
        elif n in ("wo", "wd"):
            t = t.chunk(world, -1)[rank]
        elif n in ("kcache", "vcache"):
            t = t.chunk(world, 2)[rank]
        out[n] = t.contiguous()
    return out


def self_test(run, p, rank, world, device):
    import torch
    g = torch.Generator().manual_seed(20261125)
    v = _model(p, g)
    want_logits, want_k, want_v = _reference(p, v)
    dev_in = {n: t.to(device) for n, t in _shard(v, rank, world).items()}
    del v
    out = run(dev_in)
    torch.neuron.synchronize()
    got = {n: t.detach().cpu() for n, t in out.items()}
    del dev_in, out
    VL = p["vocab"] // world
    wl = want_logits[rank * VL:(rank + 1) * VL]
    errs = []

    def rel(a, b):
        return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))

    lg = got["logits"]
    if lg.shape != wl.shape or lg.dtype != torch.float32 or rel(lg, wl) > 1e-2:
        errs.append(f"logits rel err {rel(lg, wl) if lg.shape == wl.shape else lg.shape}")
    for name, want in (("k_write", want_k), ("v_write", want_v)):
        w = want.chunk(world, 1)[rank].to(torch.bfloat16)
        t = got[name]
        if t.shape != w.shape or t.dtype != torch.bfloat16 or rel(t, w) > 2e-2:
            errs.append(f"{name} rel err {rel(t, w) if t.shape == w.shape else t.shape}")
    tok = got["next_token"]
    top = float(want_logits.max())
    if tok.dtype != torch.int64 or tok.shape != () or not (0 <= int(tok) < p["vocab"]) \
            or float(want_logits[int(tok)]) < top - 2e-2 * max(1.0, abs(top)):
        errs.append(f"next_token {tok} {tok.dtype}: reference argmax {int(want_logits.argmax())} "
                    f"logit {top:.5f}")
    if errs:
        print(f"[gemma_w4] rank {rank}: SELF-TEST FAILED: {errs}\n kernel logits[:8] {lg.flatten()[:8]}\n"
              f" reference logits[:8] {wl[:8]}", flush=True)
        # Per-layer K/V errors localize the failing phase (layer 0's v_write is the wv matvec
        # of the embedding row alone; zero-weight layers must be exactly 0).
        for name, want in (("k_write", want_k), ("v_write", want_v)):
            w = want.chunk(world, 1)[rank].double().reshape(p["layers"], -1)
            t = got[name].double().reshape(p["layers"], -1)
            d = (t - w).norm(dim=1)
            print(f"[gemma_w4] rank {rank}: {name} per-layer |err| "
                  f"{[round(float(x), 5) for x in d]} |want| "
                  f"{[round(float(x), 3) for x in w.norm(dim=1)]}", flush=True)
            print(f"[gemma_w4] rank {rank}: {name} layer 0 got[:6] {t[0, :6].tolist()} "
                  f"want[:6] {w[0, :6].tolist()}", flush=True)
        raise RuntimeError(f"gemma_w4 self-test failed on rank {rank}: {errs}")
