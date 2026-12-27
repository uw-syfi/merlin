"""Offline E4M1 6-bit expert shard packer (`tools/pack_e4m1.py`, upstream 4dfc162/8fbea2a).

Pre-packs every rank's MoE experts in the exact load-time `ep_layer_weights` + `moe_e4m1.pack_rounded` layout
(RNE on bits [1:0], cap 0x74 = 192.0, every 2048-byte kernel row -> 384 int32 words) so device startup skips
host packing (~4.5 min/load) and drops canonical FP8 expert bytes:

    <out>/shards.json                   source shards.json + {"e4m1": {...}}
    <out>/e4m1/rank{r:02d}.safetensors  L{i}.moek.up / L{i}.moek.down int32 [E_L, n * 384]

A layer with rounded weights is refused at load: `tools/exact_experts.py build` turns the packed dir into an exact one.

Usage:
    python -m merlin.serving.ergo.tools.pack_e4m1 pack \\
        --src /scratch/models/ergo/shards-v1-c32 --out /scratch/models/ergo/shards-v1-c32-e4m1 --ranks 0-63 --workers 4
    python -m merlin.serving.ergo.tools.pack_e4m1 verify \\
        --out /scratch/models/ergo/shards-v1-c32-e4m1 --samples 0:1,17:30,42:62,63:63
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PACKER = "moe_e4m1: RNE on bits [1:0], cap 0x74, 2048-byte rows -> 384 int32"
LAYOUT = "v1cpsg8-c32"


def _ranks(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _layer_tensors(sw, cfg, i: int, e0: int, e_per: int):
    import torch

    from merlin.serving.ergo.neuron.ops import moe_device as MD
    ex = [sw.expert(i, e) for e in range(e0, e0 + e_per)]
    nh = dict(sw.norms(i))
    en = nh.pop("expert_norm")
    return MD.ep_layer_weights(torch.stack([x[0] for x in ex]), torch.stack([x[1] for x in ex]),
                               torch.stack([x[2] for x in ex]), torch.stack([x[3] for x in ex]),
                               en[e0:e0 + e_per].float(), sw.full(f"layers.{i}.gate").to(torch.bfloat16),
                               nh["router_bias"].float(), list(range(e_per)))


def pack_rank(src: str, out: str, rank: int, layers=None, log=print) -> dict:
    from safetensors.torch import save_file

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.weights import ChunkedShardWeights, rank_weights
    from merlin.serving.ergo.neuron.ops import moe_e4m1 as E
    assert not E.ENABLED, "run with ERGO_MOE_E4M1_6BIT unset: builds FP8 layout then packs via pack_rounded"
    lay = PRESETS[LAYOUT]
    cfg, sw, _ = rank_weights(f"shards:{src}", lay, rank)
    e_per = cfg.num_experts // lay.moe_ep
    e0 = rank * e_per
    todo = [i for i in range(cfg.num_hidden_layers) if cfg.is_moe(i) and (layers is None or i in layers)]
    tens, rounded, t0 = {}, {}, time.time()
    for i in todo:
        Lk = _layer_tensors(sw, cfg, i, e0, e_per)
        assert Lk["lr"] and Lk["up"].shape[-1] % E.ROW == 0 and Lk["down"].shape[-1] % E.ROW == 0, (i, Lk["up"].shape)
        up_p, nu = E.pack_rounded(Lk["up"])
        dn_p, nd = E.pack_rounded(Lk["down"])
        tens[f"L{i}.moek.up"], tens[f"L{i}.moek.down"] = up_p.contiguous(), dn_p.contiguous()
        rounded[str(i)] = nu + nd
        del Lk
    if isinstance(sw, ChunkedShardWeights) and sw.cur is not None:
        sw.cur.release()
    os.makedirs(os.path.join(out, "e4m1"), exist_ok=True)
    fn = os.path.join(out, "e4m1", f"rank{rank:02d}.safetensors")
    tmp = fn + ".tmp"
    meta = dict(rank=str(rank), layers=json.dumps(todo), rounded=json.dumps(rounded), packer=PACKER)
    save_file(tens, tmp, metadata=meta)
    os.replace(tmp, fn)
    nb = sum(t.numel() * t.element_size() for t in tens.values())
    log(f"rank {rank}: {len(todo)} layers, {nb / 2**30:.2f} GiB packed, {sum(rounded.values())} bytes rounded, "
        f"{time.time() - t0:.0f} s -> {fn}")
    return dict(rank=rank, layers=len(todo), gib=nb / 2**30, rounded=sum(rounded.values()))


def cmd_pack(a) -> int:
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    assert out != src and not out.startswith(src + os.sep), f"output dir must sit outside {src}"
    os.makedirs(out, exist_ok=True)
    js = os.path.join(out, "shards.json")
    if not os.path.exists(js):
        with open(os.path.join(src, "shards.json")) as f:
            srcj = json.load(f)
        srcj["e4m1"] = dict(dir="e4m1", packer=PACKER, src=src, layout=LAYOUT, cap="0x74")
        with open(js, "w") as f:
            json.dump(srcj, f)
    ranks = _ranks(a.ranks)
    layers = _ranks(a.layers) if a.layers else None
    if a.workers <= 1:
        for r in ranks:
            if os.path.exists(os.path.join(out, "e4m1", f"rank{r:02d}.safetensors")) and not a.force:
                print(f"rank {r}: done already", flush=True)
                continue
            pack_rank(src, out, r, layers, log=lambda *x: print(*x, flush=True))
        return 0
    pend, live, rc = list(ranks), [], 0
    while pend or live:
        while pend and len(live) < a.workers:
            r = pend.pop(0)
            if os.path.exists(os.path.join(out, "e4m1", f"rank{r:02d}.safetensors")) and not a.force:
                print(f"rank {r}: done already", flush=True)
                continue
            cmd = [sys.executable, "-m", "merlin.serving.ergo.tools.pack_e4m1", "pack",
                   "--src", src, "--out", out, "--ranks", str(r), "--workers", "1"]
            if a.layers:
                cmd += ["--layers", a.layers]
            live.append((r, subprocess.Popen(cmd)))
        time.sleep(5)
        for r, p in list(live):
            if p.poll() is not None:
                live.remove((r, p))
                if p.returncode:
                    print(f"rank {r}: FAILED rc {p.returncode}", flush=True)
                    rc = 1
    return rc


def cmd_verify(a) -> int:
    out = os.path.abspath(a.out)
    with open(os.path.join(out, "shards.json")) as f:
        src = json.load(f)["e4m1"]["src"]
    bad = 0
    for s in a.samples.split(","):
        r, i = (int(x) for x in s.split(":"))
        env = dict(os.environ, ERGO_MOE_E4M1_6BIT="1")
        p = subprocess.run([sys.executable, "-m", "merlin.serving.ergo.tools.pack_e4m1", "_check1",
                            "--src", src, "--out", out, "--ranks", str(r), "--layers", str(i)],
                           env=env, capture_output=True, text=True)
        line = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
        print(f"rank {r} layer {i}: {line}" + (f" rc {p.returncode} {p.stderr[-400:]}" if p.returncode else ""),
              flush=True)
        bad += p.returncode != 0 or not line.startswith("IDENTICAL")
    print("VERIFY:", "PASS" if not bad else f"FAIL ({bad} samples)", flush=True)
    return 1 if bad else 0


def cmd_check1(a) -> int:
    import torch
    from safetensors import safe_open

    from merlin.serving.ergo.neuron.engine.layout import PRESETS
    from merlin.serving.ergo.neuron.engine.weights import rank_weights
    from merlin.serving.ergo.neuron.ops import moe_e4m1 as E
    assert E.ENABLED, "the load-time path requires ERGO_MOE_E4M1_6BIT=1"
    r, i = int(a.ranks), int(a.layers)
    lay = PRESETS[LAYOUT]
    cfg, sw, _ = rank_weights(f"shards:{a.src}", lay, r)
    e_per = cfg.num_experts // lay.moe_ep
    Lk = _layer_tensors(sw, cfg, i, r * e_per, e_per)
    assert Lk.get("e4m1"), "ep_layer_weights did not pack"
    with safe_open(os.path.join(a.out, "e4m1", f"rank{r:02d}.safetensors"), "pt") as f:
        up, dn = f.get_tensor(f"L{i}.moek.up"), f.get_tensor(f"L{i}.moek.down")
        rounded = json.loads(f.metadata()["rounded"]).get(str(i))
    same = (up.dtype == Lk["up"].dtype == torch.int32 and up.shape == Lk["up"].shape and torch.equal(up, Lk["up"])
            and dn.shape == Lk["down"].shape and torch.equal(dn, Lk["down"]) and rounded == Lk["e4m1_rounded"])
    print(("IDENTICAL" if same else "DIFFERENT") + f" up {tuple(up.shape)} down {tuple(dn.shape)} rounded {rounded} / "
          f"{Lk['e4m1_rounded']}", flush=True)
    return 0 if same else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "verify", "_check1"])
    ap.add_argument("--src", default="/scratch/models/ergo/shards-v1-c32")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranks", default="0-63")
    ap.add_argument("--layers", default="", help="optional subset of MoE layers, e.g. 1-2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--samples", default="0:1,17:30,42:62,63:63")
    a = ap.parse_args(argv)
    return {"pack": cmd_pack, "verify": cmd_verify, "_check1": cmd_check1}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
