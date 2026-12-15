"""4-core (1 Trainium2 chip) verification + timing bench for single-launch v2g MoE at T > 512
(B24 K=3 T=768, B24 K=2 T=576, B32 K=3 T=1024) vs 2-slice (2 x T/2).

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd.bench_v2g_large_t --ts 768,576

Four ranks on one chip (EP32 ranks 0, 9, 18, 27; rank 0 also loads EP32 rank 7 "hot"), real layer-1 checkpoint weights
and text-proxy inputs, no collectives during timing.
1. Self-test per T (both sets a/h):
   - single-launch s4f_dbg vs 2-slice v2r1 (T/2 + T/2): bitwise y and ids + exact host schedule row on both LNC2 progs
   - single-launch s4 vs 2-slice s4 (T/2 + T/2, distinct tags i0/i0b): bitwise y and ids, finite, pad==src, deterministic
2. Timing per T (both sets a/h, K=1 and K=4 chain, median of --iters):
   - s4_1launch_T{T}: ONE v2g s4 launch over [T, H]
   - s4_2slice_T{T}: TWO v2g s4 launches of T/2 (tags i{j}, i{j}b) concatenated (old MAX_T=512 path)
   Prints us/layer and projected 49-layer ms/step savings.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_pd import p0a, p65, p86

ROWS_FILE = "v2g_large_t_rows.jsonl"
TAGS_B = ("i0b", "i1b", "i2b", "i3b")
N_LAYERS_MOE = 49  # 48 main + 1 MTP layer


def rank_main(rank: int, world: int, pack: dict) -> None:
    beat = common.Beat(pack["hb"], rank)
    torch, dist, rt, wg, dev = p0a._setup_rank(rank, "v2g_large_t")

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import load_moe
    from merlin.serving.qwen3_8_flash_next.neuron.engine import decode_pd as DP
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_fused as MF
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g as V2G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe_decode_v2g_nki as K3

    label = pack["label"]
    ts = [int(t) for t in pack["ts"]]
    B = p0a.Bench(rank, world, beat, pack["out"], pack["iters"], pack["repeats"], pack["warm"], label, pack["cores"])
    X = torch.load(pack["x_path"])  # [N_BLOCKS, max(ts), H] bf16

    sets = {}
    for nm, epr in (("a", p86.EP_RANKS[rank]), ("h", p86.HOT_RANKS[rank])):
        if nm == "h" and epr == p86.EP_RANKS[rank]:
            sets["h"] = sets["a"]
            continue
        beat(f"{label} load weights (layer {pack['layer']}, EP32 rank {epr})")
        host = load_moe(pack["model_dir"], pack["layer"], epr, world=p86.EP, ep=p86.EP)
        op = MF.fused_operands(host)
        sw = {k: host[k].to(torch.bfloat16) for k in ("sh_gate", "sh_up", "sh_down", "sh_gate_w")}
        sh = K3.shared_slice(sw["sh_gate"], sw["sh_up"], sw["sh_down"], sw["sh_gate_w"])
        dop = {k: v.to(dev) for k, v in op.items()}
        sets[nm] = dict(epr=epr, host=host, es=int(host["expert_start"]), EL=host["w_gu"].shape[0],
                        dop=dop, dsh=tuple(t.to(dev) for t in sh))
    gate = sets["a"]["host"]["gate"].to(torch.bfloat16)
    bits = p65.bits_differ
    failures = []

    def check(tag, key, fn, crit, **extra):
        err = None
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r, err = {}, f"{type(e).__name__}: {str(e)[:600]}"
        names = [None] * world
        dist.all_gather_object(names, sorted(r) if r else [])
        keys = max(names, key=len)
        vec = torch.tensor([float(r.get(k, float("inf"))) for k in keys] + [0.0 if err is None else 1.0],
                           dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        m = dict(zip(keys, vec[:-1].tolist()))
        ok = bool(vec[-1] == 0) and bool(keys) and crit(m)
        B.row(name=f"selftest_{tag}", part="selftest", key=key, ok=ok, any_rank_raised=bool(vec[-1] > 0),
              rank0_error=err, **m, **extra)
        if not ok:
            failures.append(f"{tag} {key}: {m} {err or ''}")
        return ok

    def run_s4_2slice(S, x, live_t, fidx_half, tag_a, tag_b):
        half = x.shape[0] // 2
        xf_ = DP.fill_padded(x, live_t, p86.GROUPS) if live_t is not None else x
        ya, ia = V2G.run(xf_[:half].contiguous(), fidx_half, S["dop"], S["dsh"], tag_a)
        yb, ib = V2G.run(xf_[half:].contiguous(), fidx_half, S["dop"], S["dsh"], tag_b)
        return torch.cat([ya, yb], 0), torch.cat([ia, ib], 0)

    # ---- 1. self-test
    for T in ts:
        live = p86.mixed_live(T)
        fidx = K3.fill_index(live, p86.GROUPS)
        src = DP.fill_sources(live, p86.GROUPS)
        x_host = p86.with_garbage(X[0, :T].contiguous(), live, "nan")
        xf = DP.fill_padded(x_host, live, p86.GROUPS)
        tw, ti, _ = M.moe_router_torch_topk_first(xf, gate)
        xd, fd, xfd, lvd = x_host.to(dev), fidx.to(dev), xf.to(dev), live.to(dev)
        half = T // 2
        fidx_half = torch.arange(half, dtype=torch.int32, device=dev).reshape(half, 1).contiguous()
        for nm in ("a", "h"):
            S = sets[nm]
            beat(f"{label} selftest T={T} set={nm}")
            f_r1_half = rt.compile(lambda xs, S=S: MF.run_v2r1(xs, S["dop"], "i0"))
            f_s4f_dbg = rt.compile(lambda xs, f, S=S: V2G.run_check(xs, f, S["dop"]))
            f_s4_1 = rt.compile(lambda xs, f, S=S: V2G.run(xs, f, S["dop"], S["dsh"], "i0"))
            f_s4_2 = rt.compile(lambda xs, lv, fh, S=S: run_s4_2slice(S, xs, lv, fh, "i0", "i0b"))

            def one(S=S, f_r1_half=f_r1_half, f_s4f_dbg=f_s4f_dbg, f_s4_1=f_s4_1, f_s4_2=f_s4_2):
                ya, ia = (t.cpu() for t in f_r1_half(xfd[:half].contiguous()))
                yb, ib = (t.cpu() for t in f_r1_half(xfd[half:].contiguous()))
                yr, ir = torch.cat([ya, yb], 0), torch.cat([ia, ib], 0)
                yf, idf, dbg = (t.cpu() for t in f_s4f_dbg(xd, fd))
                y1, i1 = (t.cpu() for t in f_s4_1(xd, fd))
                y2, i2 = (t.cpu() for t in f_s4_2(xd, lvd, fidx_half))
                y1_rep, _ = (t.cpu() for t in f_s4_1(xd, fd))
                want = K3.schedule(ti, S["es"], S["EL"], topk_w=tw)["dbg"]
                d = dbg.long()
                return dict(
                    s4f_bits_vs_r1=bits(yf, yr), s4f_ids_vs_r1=bits(idf.long(), ir.long()),
                    dbg_progs_differ=float(not torch.equal(d[0], d[1])), dbg_vs_host=float(d[0].tolist() != want),
                    s4_1_vs_2_bits=bits(y1, y2), s4_1_vs_2_ids=bits(i1.long(), i2.long()),
                    s4_nonfinite=float(not bool(torch.isfinite(y1.float()).all())),
                    s4_pad_vs_src=bits(y1, y1[src]), repeat_bits=bits(y1, y1_rep),
                    n_union_0=float(d[0, 0]), n_union_1=float(d[0, 1]),
                    hot_trips=float(d[0, 6]), full_trips=float(d[0, 7]),
                )

            zero = ("s4f_bits_vs_r1", "s4f_ids_vs_r1", "dbg_progs_differ", "dbg_vs_host",
                    "s4_1_vs_2_bits", "s4_1_vs_2_ids", "s4_nonfinite", "s4_pad_vs_src", "repeat_bits")
            check("large_t", f"set_{nm}_T{T}", one, lambda m, z=zero: all(m[k] == 0 for k in z), T=T, set=nm,
                  ep=S["epr"])
            del f_r1_half, f_s4f_dbg, f_s4_1, f_s4_2
            gc.collect()

    if failures:
        raise RuntimeError(f"self-test failed: {failures}")

    # ---- 2. timing: 1-launch s4 vs 2-slice s4 (all rows live: pure kernel + concat comparison)
    for T in ts:
        xs_d = X[:, :T].contiguous().to(dev)
        fidx_d = K3.fill_index(torch.ones(T), p86.GROUPS).to(dev)
        fidx_half = torch.arange(T // 2, dtype=torch.int32, device=dev).reshape(T // 2, 1).contiguous()
        for nm in ("a", "h"):
            S = sets[nm]
            sfx = f"{'typ' if nm == 'a' else 'hot'}_T{T}"
            meta = dict(T=T, set=nm, ep_rank0=S["epr"] if rank == 0 else None)
            for kind, layer, args in (
                ("s4_1launch", lambda x, j, fd, S=S: V2G.run(x, fd, S["dop"], S["dsh"], p86.TAGS[j % 4]),
                 (xs_d, fidx_d)),
                ("s4_2slice",
                 lambda x, j, fh, S=S: run_s4_2slice(S, x, None, fh, p86.TAGS[j % 4], TAGS_B[j % 4]),
                 (xs_d, fidx_half)),
            ):
                fns = {k: rt.compile(p65.make_chain(k, layer)) for k in p86.KS}
                B.run(f"{kind}_{sfx}", fns, args, part="time", kind=kind, layer=pack["layer"], **meta)
                del fns
                gc.collect()


def summarize(out_dir: Path, ts: list[int]) -> dict:
    p = Path(out_dir) / ROWS_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []
    S = dict(selftest=[], points={}, speedup={})
    for r in rows:
        if r.get("part") == "selftest":
            S["selftest"].append({k: v for k, v in r.items() if k not in ("cores", "time", "group", "world", "chips")})
        elif r.get("part") == "time" and "t_ms" in r:
            pl = p65.per_launch(r)
            if pl:
                S["points"][r["name"]] = dict(pl, kind=r.get("kind"), T=r.get("T"))
    for T in ts:
        for st in ("typ", "hot"):
            a = S["points"].get(f"s4_2slice_{st}_T{T}", {}).get("per_launch_us")
            b = S["points"].get(f"s4_1launch_{st}_T{T}", {}).get("per_launch_us")
            if a is not None and b is not None:
                S["speedup"][f"{st}_T{T}"] = dict(two_slice_us=a, one_launch_us=b, save_us_per_layer=a - b,
                                                  save_ms_49L=(a - b) * N_LAYERS_MOE / 1000.0)
    return S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ts", default="768,576", help="comma-separated T values > 512 to verify and time (<= 1024)")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--stall", type=float, default=600.0)
    ap.add_argument("--deadline", type=float, default=1800.0)
    ap.add_argument("--exec-timeout", type=int, default=60)
    a = ap.parse_args()
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import text_proxy_rows

    ts = [int(t.strip()) for t in a.ts.split(",") if t.strip()]
    os.environ["NEURON_RT_EXEC_TIMEOUT"] = str(a.exec_timeout)
    out = common.out_dir()
    cores = common.job_cores(len(p86.EP_RANKS))
    t_max = max(ts)
    x_path = Path(common.fresh_tmp("v2g_lt_x_")) / "x.pt"
    torch.save(text_proxy_rows(a.model_dir, p86.N_BLOCKS * t_max).view(p86.N_BLOCKS, t_max, p86.H).contiguous(), x_path)
    hb = Path(common.fresh_tmp("hb_v2g_lt_"))
    pack = dict(hb=str(hb), out=str(out / ROWS_FILE), iters=a.iters, repeats=a.repeats, warm=a.warm,
                label="v2g_large_t", cores=cores, x_path=str(x_path), model_dir=a.model_dir, layer=a.layer, ts=ts)
    rc = common.spawn_watched(rank_main, cores, pack, hb, a.stall, "v2g_large_t", deadline_s=a.deadline)
    S = summarize(out, ts)
    (out / "v2g_large_t_summary.json").write_text(json.dumps(S, indent=1, default=str))
    print("== v2g_large_t selftest:", all(x.get("ok") for x in S["selftest"]), flush=True)
    for k, v in S["speedup"].items():
        print(f"   {k:12s}: 2-slice {v['two_slice_us']:6.1f} us -> 1-launch {v['one_launch_us']:6.1f} us "
              f"(save {v['save_us_per_layer']:+6.1f} us/L, {v['save_ms_49L']:+5.2f} ms / 49L)", flush=True)
    print("V2G_LARGE_T_SUMMARY " + json.dumps(S, default=str)[:8000], flush=True)
    return rc


if __name__ == "__main__":
    common.main_guard(main)
