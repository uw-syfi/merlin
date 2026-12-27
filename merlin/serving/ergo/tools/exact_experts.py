"""Routed expert shards that hold the native MXFP4 weights exactly, in the served FP8 and E4M1 formats.

The served copies share one power-of-two scale per output channel. In a few `down_proj` matrices one output channel spans
more binary orders than E4M1 (or E4M3) has, so its smallest weights were rounded. The intermediate activation
h = relu(x @ up) ** 2 has a power-of-two scale per channel too, and moving a factor 2 ** b[k] from column k of `down` into
it leaves every product h[k] * down[k, n], and so the output, unchanged bit for bit. For such an expert this tool finds
shifts b >= 0 (difference constraints, solved by fixed-point iteration) for which every weight has an exact code:

    down[n, k] = stored_down[k, n] * down_scale[n] * 2 ** -b[k]

FP8 shards: b is even and h's factor sits in up_scale (up[k, :] = stored_up[:, k] * up_scale[k] * 2 ** (b[k] / 2)), so
every reader works as before. E4M1 shards: any b; up_scale is the checkpoint's and the rank file holds
`L{i}.moek.h_scale` = 2 ** -b, which the loader multiplies into the kernel's up_scale ** 2.

    # compare every weight of every expert with the checkpoint; prints the experts that differ
    python -m merlin.serving.ergo.tools.exact_experts verify --shards <dir> --workers 24
    # write new shard dirs next to the old ones; only the listed layer:expert pairs get new bytes
    python -m merlin.serving.ergo.tools.exact_experts build --experts 5:206,... --src <fp8 dir> --out <new fp8 dir> \\
        --src-e4m1 <e4m1 dir> --out-e4m1 <new e4m1 dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from merlin.serving.ergo.weights import mxfp4 as M

EXP_MAX = 7  # the largest stored magnitude is 192 = 1.5 * 2^7 in both formats
EXP_MIN = {"e4m1": -7, "fp8": -9}  # the smallest set bit each format holds
STEP = {"e4m1": 1, "fp8": 2}  # granularity of the shifts
_Q = torch.tensor([0, -1, 0, 0, 1, 1, 2, 2] * 2, dtype=torch.int16)  # E2M1 code -> exponent of its leading bit
_HALF = torch.tensor([0, 0, 0, 1, 0, 1, 0, 1] * 2, dtype=torch.int16)  # code has a second significant bit


def exponents(blocks, scales):
    """MXFP4 [N, K/2] + [N, K/32] -> (highest, lowest) set-bit exponent of every weight [N, K]; zeros give (-9999, 9999)."""
    c = M.unpack_codes(blocks)
    q = _Q[c] + (scales.to(torch.int16) - 127).repeat_interleave(M.BLOCK, -1)
    nz = (c & 7) != 0
    return torch.where(nz, q, -9999), torch.where(nz, q - _HALF[c], 9999)


def solve_shifts(hi, lo, fmt: str, limit: int = 60):
    """Least column shifts b [K] and row exponents s [N] with EXP_MIN <= lo + b - s and hi + b - s <= EXP_MAX for every
    non-zero weight; None when there are none."""
    b, step = torch.zeros(hi.shape[1], dtype=torch.int16), STEP[fmt]
    while int(b.max()) <= limit:
        top = (hi + b).amax(1)
        s = torch.where(top > -5000, top - EXP_MAX, 0).to(torch.int16)
        need = (s[:, None] + EXP_MIN[fmt] - lo).amax(0)
        new = torch.maximum(b, (torch.div(need + step - 1, step, rounding_mode="floor") * step).to(torch.int16))
        if torch.equal(new, b):
            return b, s
        b = new
    return None


def exact_down(blocks, scales, fmt: str):
    """MXFP4 down_proj [N, K/2] / [N, K/32] -> (E4M3 bytes [K, N], down_scale [N], b [K]), checked exact."""
    from merlin.serving.ergo.neuron.ops.moe_e4m1 import round_e4m1_u8

    r = solve_shifts(*exponents(blocks, scales), fmt)
    if r is None:
        raise ValueError(f"no exact {fmt} form with power-of-two row and column scales")
    b, s = r
    ref = M.dequant(blocks, scales)
    v = ref.double() * torch.exp2(b.double()) * torch.exp2(-s.double())[:, None]
    w = v.to(torch.float32).to(torch.float8_e4m3fn).t().contiguous()
    ds, u8 = torch.exp2(s.double()).float(), w.view(torch.uint8)
    assert fmt == "fp8" or torch.equal(round_e4m1_u8(u8), u8), "not E4M1"
    assert int((u8 & 0x7F).max()) <= 0x74 and torch.equal(decode_down(w, ds, b), ref), "not exact"
    return w, ds, b


def decode_down(w, ds, b):
    """Stored down [K, N] -> the checkpoint's [N, K] fp32."""
    return w.t().contiguous().float().mul_(ds[:, None]).mul_(torch.exp2(-b.float()))  # (powers of two: exact)


def decode_up(w, us, b):
    """Stored up [H, I] -> the checkpoint's [I, H] fp32 (`b`: the part of the shift that sits in up_scale)."""
    return w.t().contiguous().float().mul_((us.double() * torch.exp2(b.double() / 2)).float()[:, None])


def shifts_of(meta: dict, layer: int, e: int, K: int):
    """b [K] of an expert, from the FP8 shard dir's shards.json."""
    c = torch.zeros(K, dtype=torch.int16)
    for k, v in meta.get("exact", {}).get("shifts", {}).get(f"{layer}:{e}", {}).items():
        c[int(k)] = v
    return c


# ------------------------------------------------------------------------------------------------ verify
def stored_layer(shard_dir: str, meta: dict, rank: int, layer: int):
    """(up, up_scale, down, down_scale, h_scale or None) as a rank loads them, E4M1 copies unpacked with the kernel's bit
    operations and blocked layouts undone."""
    from merlin.serving.ergo.neuron.engine.weights import e4m1_layer
    from merlin.serving.ergo.neuron.ops import moe_e4m1 as P
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    from merlin.serving.ergo.weights.shard import load_rank

    e4 = meta.get("e4m1")
    want = [f"L{layer}.moe.{k}" for k in ("up_scale", "down_scale") + (() if e4 else ("up", "down"))]
    w = load_rank(shard_dir, rank, names=lambda n: n in want, readers=1)
    us, ds = w[want[0]], w[want[1]]
    if not e4:
        return w[want[2]], us, w[want[3]], ds, None
    H = ds.shape[1]
    up, dn, _, h = e4m1_layer(os.path.join(shard_dir, e4["dir"]), rank, layer)
    f8 = torch.float8_e4m3fn
    return (ML.up_canonical(P.unpack_rows(up).view(f8), H), us, ML.down_canonical(P.unpack_rows(dn).view(f8), H, True), ds, h)


def _verify(a):
    shard_dir, native, layer, rank = a
    from merlin.serving.ergo.weights.checkpoint import Checkpoint

    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(shard_dir, "shards.json")))
    ck, out = Checkpoint(native), []
    up, us, dn, ds, h = stored_layer(shard_dir, meta, rank, layer)
    EL, I = us.shape
    for j in range(EL):
        e = rank * EL + j
        if meta.get("e4m1"):
            b_dn, b_up = (torch.zeros(I) if h is None else -torch.log2(h[j])), torch.zeros(I)
        else:
            b_dn = b_up = shifts_of(meta, layer, e, I)
        for proj, got in (("up_proj", lambda: decode_up(up[j], us[j], b_up)),
                          ("down_proj", lambda: decode_down(dn[j], ds[j], b_dn))):
            ref, g = ck.expert_weight_f32(layer, proj, e), got()
            n = 0 if torch.equal(ref, g) else int((ref != g).sum())  # (+0 == -0)
            out.append((layer, e, proj, ref.numel(), n, float((ref - g).abs().max()) if n else 0.0))
    return out


def cmd_verify(a) -> int:
    from multiprocessing import get_context

    from merlin.serving.ergo.weights.shard import ShardSet

    ss = ShardSet(a.shards)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else range(1, 64)
    ranks = [int(x) for x in a.ranks.split(",")] if a.ranks else range(int(ss.layout["moe_ep"]))
    jobs = [(a.shards, a.native, i, r) for i in layers for r in ranks]
    tot, mats, bad = 0, 0, []
    with get_context("spawn").Pool(a.workers) as p:
        for k, res in enumerate(p.imap_unordered(_verify, jobs)):
            for r in res:
                tot, mats = tot + r[3], mats + 1
                if r[4]:
                    bad.append(r)
                    print(f"DIFFERS layer {r[0]} expert {r[1]} {r[2]}: {r[4]} of {r[3]} weights, max abs {r[5]:.3e}", flush=True)
            if k % 256 == 255:
                print(f"{k + 1} / {len(jobs)} layer-ranks", flush=True)
    print(f"{'EXACT' if not bad else 'NOT EXACT'}: {mats} matrices, {tot} weights compared, {sum(b[4] for b in bad)} differ in "
          f"{len(bad)} matrices" + (f"; --experts {','.join(sorted({f'{b[0]}:{b[1]}' for b in bad}))}" if bad else ""))
    return bool(bad)


# ------------------------------------------------------------------------------------------------ build
def cmd_build(a) -> int:
    from safetensors import safe_open
    from safetensors.torch import save_file

    from merlin.serving.ergo.neuron.ops import moe_e4m1 as P
    from merlin.serving.ergo.neuron.ops import moe_layout as ML
    from merlin.serving.ergo.weights.checkpoint import Checkpoint
    from merlin.serving.ergo.weights.shard import Entry, ShardSet, load_rank, tensor_entry

    src, out, src4, out4 = (os.path.abspath(p) for p in (a.src, a.out, a.src_e4m1, a.out_e4m1))
    for d in (out, out4):
        if os.path.exists(d):
            raise SystemExit(f"{d} exists: shard dirs are never written over")
    pairs = sorted(tuple(int(x) for x in p.split(":")) for p in a.experts.split(","))
    ck, ss = Checkpoint(a.native), ShardSet(src)
    EL, n_ranks = 256 // int(ss.layout["moe_ep"]), int(ss.layout["moe_ep"])
    assert int(ss.layout["moe_tp"]) == 1, "whole experts only"
    fp8, e4, packed, shifts = {}, {}, {}, {}
    for i, rank in sorted({(i, e // EL) for i, e in pairs}):
        names = [f"L{i}.moe.{k}" for k in ("up_scale", "down", "down_scale")]
        w = load_rank(src, rank, names=lambda n: n in names, readers=1)
        us, dn, ds = (w[n].clone() for n in names)
        dn4, ds4, h = dn.clone(), ds.clone(), torch.ones_like(us)
        for j in range(EL):
            e = rank * EL + j
            if (i, e) not in pairs:
                continue
            b, s = ck.experts(i, "down_proj", slice(e, e + 1))
            dn[j], ds[j], c = exact_down(b[0], s[0], "fp8")
            us[j] *= torch.exp2(-c.double() / 2).float()
            shifts[f"{i}:{e}"] = {str(k): int(c[k]) for k in torch.nonzero(c).flatten().tolist()}
            dn4[j], ds4[j], c4 = exact_down(b[0], s[0], "e4m1")
            h[j] = torch.exp2(-c4.double()).float()
            print(f"layer {i} expert {e} (rank {rank}): exact; channels shifted (largest shift): fp8 {int((c != 0).sum())} "
                  f"({int(c.max())}), e4m1 {int((c4 != 0).sum())} ({int(c4.max())})", flush=True)
        fp8.update({f"{n}.r{rank}": t for n, t in zip(names, (us, dn, ds))})
        e4[f"L{i}.moe.down_scale.r{rank}"] = ds4
        p = P.e4m1_weight(ML.down_qblocked(dn4))
        packed.setdefault(rank, {}).update({f"L{i}.moek.down": p, f"L{i}.moek.h_scale": h})

    def write(dst, base, tens, extra):
        """`tens` in a new file of `dst`, and base's shards.json with their entries pointing there."""
        fn = os.path.join(dst, "experts-exact.safetensors")
        save_file({k: t.contiguous() for k, t in tens.items()}, fn)
        meta = json.load(open(os.path.join(base, "shards.json")))
        for key in tens:
            n, r = key.rsplit(".r", 1)
            ents = meta["ranks"][r]["entries"]
            k = next(k for k, v in enumerate(ents) if v[0] == n)
            new, old = tensor_entry(fn, os.path.basename(fn), key, n, "experts"), Entry.from_json(ents[k])
            assert (new.dtype, new.shape, new.nbytes) == (old.dtype, old.shape, old.nbytes), (key, new, old)
            ents[k] = new.to_json()
        meta["files"] = sorted({v[1] for r in meta["ranks"].values() for v in r["entries"]})
        meta.update(extra(meta))
        with open(os.path.join(dst, "shards.json"), "w") as f:
            json.dump(meta, f)

    d = json.load(open(os.path.join(src4, "shards.json")))["e4m1"]["dir"]
    os.makedirs(os.path.join(out4, d))
    os.makedirs(out)
    for r in range(n_ranks):
        f = f"rank{r:02d}.safetensors"
        old, new = os.path.join(src4, d, f), os.path.join(out4, d, f)
        if r not in packed:  # exact already
            os.symlink(os.path.relpath(old, os.path.join(out4, d)), new)
            continue
        with safe_open(old, "pt") as g:
            meta = g.metadata()
            t = {k: packed[r].pop(k, None) if k in packed[r] else g.get_tensor(k) for k in g.keys()}
        t.update(packed[r])  # h_scale
        rounded = json.loads(meta["rounded"])
        rounded.update({str(i): 0 for i, e in pairs if e // EL == r})
        meta["rounded"] = json.dumps(rounded)
        save_file(t, new, metadata=meta)
        print(f"{new}: {sum(rounded.values())} weights rounded", flush=True)
    write(out, src, fp8, lambda m: dict(exact=dict(shifts=shifts)))
    write(out4, src4, e4, lambda m: dict(e4m1=dict(m["e4m1"], src=out)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "build"])
    root = "/scratch/models/ergo/"
    ap.add_argument("--native", default=root + "mxfp4")
    ap.add_argument("--shards")
    ap.add_argument("--layers", default="")
    ap.add_argument("--ranks", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--experts")
    for k in ("--src", "--out", "--src-e4m1", "--out-e4m1"):
        ap.add_argument(k)
    a = ap.parse_args(argv)
    return (cmd_verify if a.cmd == "verify" else cmd_build)(a)


if __name__ == "__main__":
    sys.exit(main())
