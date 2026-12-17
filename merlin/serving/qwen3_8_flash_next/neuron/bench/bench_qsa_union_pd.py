"""Plan 45's union back (ops/qsa_union_pd.py) on ONE rank of the P/D prefill engine's layout (TP4, kv_shards 2: KV
head 0, the given shard, 6 Q heads per rank), piece by piece, with the masked scan back (kv_shards 2) as control.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_union_pd [--ranks 4]
    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_union_pd --summary DIR/qsa_union_pd.jsonl

Each piece is its own compiled program on one logical core (rt.compile), timed on device under the NRT system
profile (`rt.device_bench`); one layer's work on one rank. The module patches kv_shards 2 into qsa_sharded
(`synth._patch_kv_shards(2)`: the scan's token layout, ntile, the q gather and the merge) in every rank.

Before its cases every rank runs `union_pd_self_test` (prep + plan + attention at every --self-test-kts KT against
the host fp32 reference on adversarial selections, at the --self-test shapes, default 2048 x 131,072 and 128 x
65,536); a mismatch prints both sides and is written, the cases still run, and the rank then exits non-zero.

Shapes are T:C:end:mask:shard. mask "fitted": `fitted_selection` (per-tile unions fitted to j94's kv_shards 2 curve,
256 groups per row per shard); "wide": the same with twice the union (a random-scores worst case); "real": j94's
layer-3 group biases re-sharded to kv_shards 2 (bench/data/qsa_masks_j94.npz: T = 1024 rows ending at 90,112, C
131,072). Positions are end - T .. end - 1. The pools hold NBLK = 2,145 blocks (one shard's 2,048 at C 131,072 +
97), the self-test's size.

Pieces (_K<kt>: keys per trip, 1024 or 2048):
  union_glue        the torch operands: q gather (stand-in all-gather), q layout / scale, pbase
  union_prep        the union prep kernel (words, topk compaction, slot records, union sizes)
  union_plan_K<kt>  the plan kernel (trip streams, batched-gather indices, per-trip V tiles)
  union_attn_K<kt>  the served attention (UP.PD_VARIANT, by default "pe": batched K / V row gathers + TensorE K^T;
                    rows carry served_variant and oob, the out-of-bounds form UP.PD_OOB); its row also has the
                    streams (trips per program, positions run), ms per trip, us per 1024 trip keys, and against
                    back_kernel's outputs on the same inputs (the scan): rel-L2 of o / l, max |m| difference, rows
                    with a key in one only
  union_attnpe_K<kt> / union_attndma_K<kt> the attention's variant pe / full (K^T by indirect DMA transposes)
  union_nodma_K<kt> the full variant's compute only (no K / V DMA; o / m / l written): us per 1024 trip keys
  union_gather_K<kt> the full variant's DMA only (K transposes + V gathers, compute stubbed, a live sink): GB/s per
                    program over the trips' K + V bytes
  union_merge       the union back's tail on union_attn_K1024's outputs: the LSE merge on the padded rows, the cut
                    to T, the output's fusion-barrier copy, gate + o_proj (`union_merge`)
  union_back_K<kt>  the union back as one region: glue + prep + plan + attention + merge + gate + o_proj; its row has
                    the rel-L2 of its output against the scan back's and the NEFF's feature flags
  union_backpe_K<kt> / union_backdma_K<kt> the union back region with the attention's variant pe / full
  union_backagain_K<kt> union_back_K<kt>'s compiled region (the same loaded model) executed again where it stands
                    in --pieces (with --order given: after the pieces between; the hang's bisect)
  union_backfused_K<kt> the same region without the output barrier (gate / o_proj fused with the merge: the NEFF
                    carries neff_feature_indirect_memcpy_bound_check): the round-2 hang's confirmation arm, not in
                    the default pieces (run it alone, last, with a short --exec-timeout)
  back              the scan back as prefill_back's sparse path: masked_prep + scan kernel + merge + gate + o_proj
  back_prep         the scan's operands (masked_prep)
  back_kernel       the scan kernel alone

Plan 60 (--p60): the two-half back at the 262,144 bucket as the P/D prefill engine serves it: the split back
(program.py `back_split_stages`: per window `qsa_sharded.prefill_back_h0` in one region, `prefill_back_h1` in a
second; one union kernel set per NEFF, j231 / j235).
Items T:nwin:end:shard:arms (--p60-items; spread over the ranks by index): nwin windows of T rows (the engine's 4 x
512, or one 2048-row call), every window a request chunk ending at `end` (or at its own end: "e0/e1/..") in the
262,144 bucket, each with its own block table and fitted masks (seeded by window); the layer's back over the windows
(QSA attention + merge + gate + o_proj, as program.py's window back):
  e262   the engine's split back at C 262,144 (2 regions per window: 8 launches at 4 x 512)
  d262   j235's bench split form (half 0's kernels | half 1's + the join + the tail, q gathered in both): e262's twin
  s262   impl "auto" at C 262,144: the served masked scan (masked_prep + scan kernel + merge), the control
  u131   impl "union_pd" at C 131,072 on the half-0 slices of the same operands (end <= 131,072): the one-pass union;
         with e262 the layer-level bitwise arm (shallow rows bit for bit)
  u262   (j225 / j235) both halves in one region: no longer reachable through `prefill_back` (the scan there)
  attr   window 0's back in pieces (each its own program): h<i>_glue (the half's bias / block table / position
         slice + the kernels' torch operands), h<i>_prep, h<i>_plan, h<i>_attn for halves 0 and 1, merge
         (`merge_halves`), tail (cross-shard merge, gate, o_proj); half 1's pieces + merge are its second-half cost
Before the items every rank runs the self-test at each --p60-self-test T and --p60-self-test-arms form: "engine" is
the engine's startup call (`qsa_sharded.union_pd_self_test`, contexts 131,072 and 262,144: 262k in the split form,
and the 131k window region of 2048 / T windows). Rows -> qsa_union_pd.jsonl (kind qsa_union_pd_p60; the self-test's
rows carry suite "p60"); --summary prints them against plan 60's predictions and kill lines (the ship job's: e262
present, `_p60_ship_lines`).

Each rank runs its cases' other pieces first and the union_back regions last (--order given: as listed; the
regions' comparisons with the scan back run after the case's last piece). --fillers N first loads N tiny distinct
NEFFs (kept loaded). Rows ->
$VIBESYS_ARTIFACTS_DIR/qsa_union_pd.jsonl (--tag adds a "tag" field). Work items are spread over --ranks cores (no
collectives). --exec-timeout sets NEURON_RT_EXEC_TIMEOUT for the ranks (a hung NEFF fails its piece in that many
seconds instead of 300).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_2chip import device_memory, kernel_sha
from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

REAL_MASKS = Path(__file__).resolve().parent / "data" / "qsa_masks_j94.npz"
SHAPES = ("2048:65536:65536:fitted:1", "2048:131072:102400:fitted:1", "2048:131072:131072:fitted:1",
          "1024:131072:90112:real:0", "1024:131072:90112:real:1", "2048:131072:131072:wide:1")
KTS = (1024, 2048)
UNION = ("union_glue", "union_prep") + tuple(f"union_{p}_K{k}" for p in ("plan", "attn", "attndma", "nodma", "gather")
                                              for k in KTS) + ("union_merge",) + tuple(f"union_back_K{k}" for k in KTS) + (
                                                  "union_backdma_K1024",)
REGIONS = ("union_back", "union_backpe", "union_backdma")  # regions compared with the scan back
SCAN = ("back", "back_prep", "back_kernel")
PIECES = SCAN + UNION
SHARDS, HL, D, H, HIDDEN = 2, 6, 256, 12, 2560
NBLK = 2145


def neffs_since(t0: float) -> list:
    """NEFFs the native compile cache gained since t0: [(file, bytes, has neff_feature_indirect_memcpy_bound_check)]
    (round 2: the union kernels hang in a NEFF with that feature)."""
    import glob
    import io
    import tarfile

    root = os.environ.get("NEURON_LIBTORCH_CACHE_ROOT", "/cache/libtorch")
    out = []
    for f in glob.glob(os.path.join(root, "**", "*.neff"), recursive=True):
        try:
            if os.path.getmtime(f) < t0:
                continue
            b = open(f, "rb").read()
            tf = tarfile.open(fileobj=io.BytesIO(b[1024:]), mode="r:*")
            feats = set()
            for m in tf.getmembers():
                if m.name.endswith("def.json"):
                    feats |= set(json.loads(tf.extractfile(m).read()).get("neff_features", []))
            out.append((os.path.basename(f)[:16], len(b), "neff_feature_indirect_memcpy_bound_check" in feats))
        except Exception as e:  # noqa: BLE001 - diagnostics only
            out.append((os.path.basename(f)[:16], 0, f"{type(e).__name__}"))
    return out


def parse_shape(s: str):
    """T:C:end:mask:shard -> (T, C, end, mask, shard)."""
    p = s.split(":")
    T, C, end = (int(v) for v in p[:3])
    return T, C, end, p[3] if len(p) > 3 else "fitted", int(p[4]) if len(p) > 4 else 1


def split_piece(name: str):
    """"union_attn_K1024" -> ("union_attn", 1024); "union_glue" -> ("union_glue", None)."""
    base, _, k = name.rpartition("_K")
    if base and k.isdigit():
        return base, int(k)
    return name, None


class PDCase:
    """Inputs of one (T, C, end, mask, shard) on the device (one rank of TP4 x kv_shards 2) and the pieces."""

    def __init__(self, T, C, end, mask, shard, dev):
        import numpy as np
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        self.T, self.C, self.end, self.mask, self.shard_i = T, C, end, mask, shard
        g = torch.Generator().manual_seed(T * 7 + C + end + shard)
        LB, NL = C // (Q.BLOCK_SIZE * SHARDS), C // (Q.RATIO * SHARDS)
        if LB >= NBLK:
            raise ValueError(f"C {C}: {LB} local blocks do not fit the {NBLK}-block pools")
        cache = Q.new_cache(NBLK, 1)
        cache["k"].copy_((torch.randn(cache["k"].shape, generator=g) * 0.5).to(torch.bfloat16))
        cache["v"].copy_(torch.randn(cache["v"].shape, generator=g).to(torch.bfloat16))
        self.cache = {k: v.to(dev) for k, v in cache.items() if k in ("k", "v")}
        self.k_host, self.v_host = cache["k"], cache["v"]
        lbt = (torch.randperm(NBLK - 1, generator=g)[:LB] + 1).to(torch.int32)
        self.lbt_host = lbt.view(1, LB)
        self.lbt = lbt.to(dev)
        pos = torch.arange(end - T, end, dtype=torch.int32)
        self.pos_host = pos.view(1, T)
        self.pos = pos.to(dev)
        sh = torch.tensor([shard], dtype=torch.int64)
        self.shard_host, self.shard = sh, sh.to(dev)
        if mask == "real":
            sel, start, Cm = UP.j94_masks_ks2(REAL_MASKS, end, shard)
            if Cm != C or start != end - T:
                raise ValueError(f"real masks end {end}: C {Cm}, start {start}; not C {C}, T {T}")
            gb = torch.from_numpy(np.where(sel, 0.0, UP.S.GROUP_BIAS).astype(np.float32)).to(torch.bfloat16)
        elif mask in ("fitted", "wide"):
            sel = UP.fitted_selection(T, end, shard, SHARDS, NL, scale=2.0 if mask == "wide" else 1.0)
            gb = UP.group_bias_ks(sel, self.pos_host, sh, SHARDS)
        else:
            raise ValueError(f"mask {mask!r}: fitted, wide or real")
        self.gb_host = gb
        self.gb = gb.to(dev)
        self.q = (torch.randn(T, HL, D, generator=g) * 2.0).to(torch.bfloat16).to(dev)
        self.gate = torch.randn(T, HL, D, generator=g).to(torch.bfloat16).to(dev)
        self.o_w = (torch.randn(HIDDEN, HL * D, generator=g) * 0.02).to(torch.bfloat16).to(dev)

    def pieces(self, names):
        """{piece: compiled fn} (every tensor an argument, as in the engine's regions)."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        T = self.T
        K = UP.union_kernels()
        ag = lambda t: torch.cat([t] * SHARDS, 0)  # noqa: E731 - single-rank stand-ins (shapes only)
        rs = lambda t: t[: t.shape[0] // SHARDS] * 1.0  # noqa: E731

        def union_glue(q, gb, pos, lbt, shard):
            return UP.union_glue(S._gather_q(q, ag), lbt.view(1, -1), pos.view(1, T), gb, shard, SHARDS)

        def union_prep(gb, lb):
            return K["qsa_union_prep_pd"](gb, lb)

        def plan_at(kt):
            def union_plan(rec, ucnt, pbase):
                return K["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(SHARDS, kt, rec.device))
            return union_plan

        def attn_at(variant):
            def union_attn(qx, k, v, recG, metaF, Vf, n):
                return K["qsa_union_attn_pd"](qx, k, v, recG, metaF, Vf, n, UP.variant_arg(variant, qx.device))
            return union_attn

        def union_merge(o, m, l_, gate, o_w):
            return Q.qsa_output(UP.union_merge(o, m, l_, T, ag, rs, gate.dtype), gate, o_w)

        def back_union_at(kt, out_barrier=True, variant=None):  # None: UP.PD_VARIANT (the served attention)
            def union_back(q, gate, gb, k, v, pos, lbt, shard, o_w):
                attn = UP.union_back(q[None], {"k": k, "v": v}, lbt.view(1, -1), pos.view(1, T), gb, shard, ag, rs,
                                     SHARDS, kt, out_barrier=out_barrier, variant=variant)[0]
                return Q.qsa_output(attn, gate, o_w)
            return union_back

        def back(q, gate, gb, k, v, pos, lbt, shard, o_w):
            attn = S.attention_masked_nki(q[None], {"k": k, "v": v}, lbt.view(1, -1), pos.view(1, T), gb, shard, ag,
                                          rs)[0]
            return Q.qsa_output(attn, gate, o_w)

        def back_prep(q, gb, k, v, pos, lbt, shard):
            return S.masked_prep(q, k, v, lbt.view(1, -1), pos.view(1, T), gb, shard, ag)

        def back_kernel(qT, kT, vt, gb, prel, nt):
            return S._masked_kernel()[2](qT, kT, vt, gb, prel, nt)

        fns = {}
        for name in names:
            base, kt = split_piece(name)
            f = {"union_glue": union_glue, "union_prep": union_prep, "union_merge": union_merge, "back": back,
                 "back_prep": back_prep, "back_kernel": back_kernel}.get(base)
            if base == "union_backagain":
                continue
            if f is None:
                f = {"union_plan": lambda: plan_at(kt), "union_attn": lambda: attn_at(UP.PD_VARIANT),
                     "union_attnpe": lambda: attn_at("pe"), "union_attndma": lambda: attn_at("full"),
                     "union_nodma": lambda: attn_at("nodma"),
                     "union_gather": lambda: attn_at("gather"), "union_back": lambda: back_union_at(kt),
                     "union_backfused": lambda: back_union_at(kt, False),
                     "union_backpe": lambda: back_union_at(kt, True, "pe"),
                     "union_backdma": lambda: back_union_at(kt, True, "full")}[base]()
            fns[name] = rt.compile(f)
        for name in names:  # the same compiled region, so the same loaded model
            if name.startswith("union_backagain_"):
                fns[name] = fns[name.replace("union_backagain_", "union_back_")]
        return fns

    def run(self, names, iters, log):
        """Yield (piece, row) per requested piece; inputs come from compiled upstream pieces."""
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        need_names = set(names) | {"union_glue", "union_prep", "back_prep", "back_kernel"}
        need_names |= {f"union_plan_K{split_piece(n)[1]}" for n in names if split_piece(n)[1]}
        need_names |= {"union_plan_K1024", "union_attn_K1024"} if "union_merge" in names else set()
        need_names |= {n.replace("union_backagain_", "union_back_") for n in names if n.startswith("union_backagain_")}
        need_names |= {"back"} if any(split_piece(n)[0] in REGIONS for n in names) else set()
        fns = self.pieces(sorted(need_names))
        c = self.cache
        env = {}

        def need(key):
            if key not in env:
                if key == "glue":
                    env[key] = fns["union_glue"](self.q, self.gb, self.pos, self.lbt, self.shard)
                elif key == "rec":
                    env[key] = fns["union_prep"](*need("glue")[:2])
                elif key.startswith("plan"):
                    env[key] = fns[f"union_plan_K{key[4:]}"](*need("rec"), need("glue")[3])
                elif key.startswith("attn"):
                    env[key] = fns[f"union_attn_K{key[4:]}"](need("glue")[2], c["k"], c["v"], *need(f"plan{key[4:]}"))
                elif key == "prep":
                    env[key] = fns["back_prep"](self.q, self.gb, c["k"], c["v"], self.pos, self.lbt, self.shard)
                elif key == "kern":
                    env[key] = fns["back_kernel"](*need("prep"))
                elif key == "back_out":
                    env[key] = fns["back"](*args("back"))
                rt.wait(env[key])
            return env[key]

        def args(name):
            base, kt = split_piece(name)
            if base == "back" or base.startswith("union_back"):
                return (self.q, self.gate, self.gb, c["k"], c["v"], self.pos, self.lbt, self.shard, self.o_w)
            if base == "back_prep":
                return (self.q, self.gb, c["k"], c["v"], self.pos, self.lbt, self.shard)
            if base == "back_kernel":
                return need("prep")
            if base == "union_glue":
                return (self.q, self.gb, self.pos, self.lbt, self.shard)
            if base == "union_prep":
                return need("glue")[:2]
            if base == "union_plan":
                return (*need("rec"), need("glue")[3])
            if base in ("union_attn", "union_attnpe", "union_attndma", "union_nodma", "union_gather"):
                return (need("glue")[2], c["k"], c["v"], *need(f"plan{kt}"))
            if base == "union_merge":
                return (*need("attn1024"), self.gate, self.o_w)
            raise KeyError(name)

        deferred = []  # (name, row, output on the host): region rows, compared with the scan back after the loop
        for name in names:
            row = dict(piece=name, served_variant=UP.PD_VARIANT, oob=UP.PD_OOB)
            out_host = None
            try:
                a = args(name)
                base, kt = split_piece(name)
                t = time.time()
                try:
                    out = fns[name](*a)
                    rt.wait(out)
                finally:  # the region's NEFF flags, also when it fails
                    if base.startswith("union_back"):
                        row["neffs_new"] = neffs_since(t - 1.0)
                row["first_call_s"] = time.time() - t
                if kt and not base.startswith("union_back"):
                    row.update(self.stream_stats(need("rec")[1], need(f"plan{kt}")[3], kt))
                try:  # the comparisons never cost a piece its timing (j177)
                    if base in ("union_attn", "union_attnpe", "union_attndma"):  # vs the scan kernel, same inputs
                        o, m, l_ = UP.union_attn_outputs(*(t_.cpu() for t_ in out), self.T)
                        so, sm, sl = (t_.cpu() for t_ in need("kern"))
                        st = UP.partials_stats(o, m, l_, so.reshape(self.T, H, D), sm.reshape(self.T, H),
                                               sl.reshape(self.T, H))
                        row.update({f"vs_scan_{k}": v for k, v in st.items()})
                    if base in REGIONS or base == "union_backagain":
                        out_host = out.cpu().float()
                except Exception as e:  # noqa: BLE001
                    row["vs_scan_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                for attempt in range(3):  # j177: a system profile once held 9 of 10 executions
                    try:
                        r = rt.device_bench(fns[name], *a, iters=iters, warm=3)
                        break
                    except RuntimeError as e:
                        if "not a multiple of iters" not in str(e) or attempt == 2:
                            raise
                        row.setdefault("profile_retries", []).append(str(e)[:120])
                row.update(device_ms=r["total_median_ms"], p90_ms=r["p90_ms"], launches=len(r["neffs"]),
                           per_launch={k: v["median_ms"] for k, v in r["neffs"].items()})
                shutil.rmtree(r["prof_dir"], ignore_errors=True)
                if row.get("positions_run") and row["device_ms"] > 0:
                    us = row["device_ms"] * 1e3
                    row.update(ms_per_trip=row["device_ms"] / row["positions_run"],
                               us_per_1024_trip_keys=us / (row["positions_run"] * kt / 1024),
                               us_per_1024_union_keys=us / max(1, row["union_keys_max_program"] / 1024),
                               gbps_trips=row["trip_bytes_run"] / (row["device_ms"] * 1e6))
            except Exception as e:  # noqa: BLE001 - recorded; the next piece still runs
                row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                log(f"[{self.T}x{self.end} {self.mask} s{self.shard_i} {name}] FAILED {row['error']}\n"
                    f"{traceback.format_exc()[-1500:]}")
            if out_host is not None:
                deferred.append((name, row, out_host))
            else:
                yield name, row
        for name, row, out_host in deferred:  # the scan back only now: it is not in the regions' history
            try:
                ref = need("back_out").cpu().float()
                row["vs_scan_back_rel_l2"] = float((out_host - ref).norm() / ref.norm().clamp_min(1e-30))
            except Exception as e:  # noqa: BLE001
                row["vs_scan_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            yield name, row

    @staticmethod
    def stream_stats(ucnt, n_iter, kt):
        """Per program (tiles p, p + 2, ...): trips max(ceil(U / (KT / 4)), 1), union groups; positions the loop runs
        (2 ceil(n_iter / 2) iterations x U trips) and their K + V bytes."""
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        u = ucnt.cpu().view(-1).long()
        spt = kt // 4
        tr = ((u + spt - 1) // spt).clamp_min(1)
        tp = [int(tr[p::2].sum()) for p in range(2)]
        up = [int(u[p::2].sum()) for p in range(2)]
        n = int(n_iter.cpu().view(-1)[0])
        U = UP.RINGS[kt]
        run = (n + n % 2) * U
        return dict(kt=kt, ring=U, tiles=int(u.numel()), union_mean=float(u.float().mean()), union_max=int(u.max()),
                    trips_per_program=tp, trips_max_program=max(tp), union_keys_max_program=4 * max(up), n_iter=n,
                    positions_run=run, trip_bytes_run=run * spt * 2048 * 2)


def rank_main(rank: int, world: int, pack) -> None:
    a, hb_dir, out_path = pack
    beat = common.Beat(hb_dir, rank)
    beat("start")
    os.chdir(common.fresh_tmp(f"ncc_qsaupd_r{rank}_"))
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    S.configure(SHARDS)  # the P/D prefill engine's kv_shards 2 (its served scan qsa_masked_attn_s2, q gather, merge)
    S._masked_kernel()  # build the kv_shards 2 scan kernel now: an nki.jit kernel cannot be defined in a trace (j177)
    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    dev = rt.device(0)
    names = [p for p in a.pieces.split(",") if p]
    shapes = [parse_shape(x) for x in a.shapes.split(",") if x.strip()]
    items = [s for i, s in enumerate(shapes) if i % world == rank]

    def log(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    if a.tag:
        _write = common.write_row
        common.write_row = lambda path, row: _write(path, {**row, "tag": a.tag})
    failed = []
    fillers = []  # kept: their models stay loaded
    if a.fillers:
        import torch

        beat(f"{a.fillers} filler NEFFs")
        for i in range(a.fillers):  # distinct shapes: one NEFF each
            f = rt.compile(lambda x, i=i: x * float(i + 2) + 1.0)
            rt.wait(f(torch.ones(128, 64 + i, device=dev)))
            fillers.append(f)
    if a.p60_diag:
        return p60_diag_rank(rank, world, a, dev, core, beat, log, out_path)
    if a.p60:
        return p60_rank(rank, world, a, dev, core, beat, log, out_path)
    if a.self_test:  # the kernels' startup self-test; a mismatch makes the rank exit non-zero after its cases
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        st = tuple(tuple(int(v) for v in x.split(":")) for x in a.self_test.split(",") if x.strip())
        kts = tuple(int(k) for k in a.self_test_kts.split(",") if k)
        beat(f"union pd self-test {st} KT {kts}")
        t = time.time()
        row = dict(kind="qsa_union_pd_self_test", impl="union_pd", backend="device", core=core,
                   args=dict(shapes=st, kts=kts, shards=SHARDS), device_ms=0.0)
        try:
            row["stats"] = UP.union_pd_self_test(dev, st, SHARDS, kts, compile_fn=rt.compile, log=log)
        except RuntimeError as e:
            log(f"self-test FAILED: {e}")
            row["error"] = str(e)[:3000]
            failed.append("union_pd_self_test")
        row["seconds"] = time.time() - t
        common.write_row(Path(out_path), row)
    # the regions holding every kernel and the merge run last, after every case's pieces (j177: a hung region left
    # the rank's runtime unusable for everything after it)
    last = [n for n in names if n.startswith("union_back")] if a.order == "regions_last" else []
    first = [n for n in names if n not in last]
    cases = []
    for T, C, end, mask, shard in items:
        beat(f"case T={T} C={C} end={end} {mask} s{shard}")
        try:
            cases.append(PDCase(T, C, end, mask, shard, dev))
        except Exception as e:  # noqa: BLE001
            log(f"case {T}x{end} FAILED {type(e).__name__}: {e}")
            common.write_row(Path(out_path), dict(kind="qsa_union_pd_piece", piece="case", device_ms=0.0,
                                                  args=dict(T=T, C=C, end=end, mask=mask, shard=shard),
                                                  error=f"{type(e).__name__}: {str(e)[:500]}"))
    for pass_names in (first, last):
        if a.release and pass_names is last and last:  # unload what ran so far (the hang's bisect)
            import gc

            import torch

            beat("release: dynamo reset + gc before the regions")
            m0 = device_memory(core)
            fillers.clear()
            torch._dynamo.reset()
            gc.collect()
            common.write_row(Path(out_path), dict(kind="qsa_union_pd_release", core=core, device_ms=0.0, args={},
                                                  hbm_before=m0, hbm_after=device_memory(core)))
        for case in cases:
            if not pass_names:
                continue
            T, C, end, mask, shard = case.T, case.C, case.end, case.mask, case.shard_i
            mem0 = device_memory(core)
            for name, row in case.run(pass_names, a.iters, log):
                row.update(kind="qsa_union_pd_piece", impl="union_pd", backend="device", core=core,
                           args=dict(T=T, C=C, end=end, mask=mask, shard=shard, layout="tp4_ks2_kvhead0"),
                           hbm_case=mem0, hbm_after=device_memory(core), env=common.env_meta(), kernels=kernel_sha())
                row.setdefault("device_ms", 0.0)
                common.write_row(Path(out_path), row)
                beat(f"T={T} end={end} {mask} s{shard} {name} {row.get('device_ms', 0):.3f} ms "
                     f"{row.get('error', '')[:80]}")
    beat("finished")
    if failed:
        raise RuntimeError(f"union pd self-test failed: {failed}")


# ----------------------------------------------------------------------------- plan 60: the two-half 262k back
P60_C = 262144
# the ship job (after j235): the engine's split back (e262) at in-service depths against the served scan (s262), the
# shallow items bitwise the one-pass 131k union (u131), j235's bench split form (d262) bitwise beside it; one item's
# windows at four depths (varlen windows of four requests in one 262k step)
P60_ITEMS = ("512:4:100352:1:u131,e262,d262,s262", "512:4:131072:0:u131,e262", "512:4:143360:1:e262,s262",
             "512:4:184320:1:e262,s262", "512:4:229376:1:e262,s262", "512:4:184320:0:e262,s262",
             "512:4:100352/143360/184320/229376:1:e262,s262", "512:4:245760:1:e262,d262,s262")
P60_REGIONS = ("u131", "u262", "d262", "e262", "s262")
P60_HALF = ("glue", "prep", "plan", "attn")
P60_PIECES = tuple(f"h{h}_{p}" for h in (0, 1) for p in P60_HALF) + ("merge", "tail")
# plan 60's frozen predictions, 4 x 512 windows, ms per layer on one rank: (two-half back, served scan)
P60_PRED = {100352: ((10.5, 12.5), (26.0, 30.0)), 180224: ((11.0, 13.5), (41.0, 47.0)),
            245760: ((11.5, 14.0), (55.0, 61.0))}
# the ship job's frozen predictions, 4 x 512 shard 1 (s0: shard 0), ms per layer: (e262, s262); from j235 (d262 15.01 /
# 13.58 / 13.40 at 100352 / 180224 / 245760, s262 linear in depth: 27.7 + 0.214 ms per 1k positions past 100352)
P60E_PRED = {"100352": ((14.5, 15.5), (26.0, 30.0)), "131072:s0": ((14.8, 15.8), None),
             "143360": ((13.8, 15.3), (34.0, 40.0)), "184320": ((13.2, 14.2), (42.5, 49.0)),
             "229376": ((13.0, 14.0), (52.0, 58.5)), "184320:s0": ((13.2, 14.2), (42.5, 49.0)),
             "100352/143360/184320/229376": ((13.5, 15.0), (38.0, 45.0)), "245760": ((13.0, 13.9), (55.0, 61.0))}
P60E_LAYERS = 13          # QSA layers per prefill step (a 262k step runs the back 13 times)
P60E_VS_SCAN = 6e-3       # e262 vs s262 rel-L2 after o_proj (j235: u131 / d262 vs s262 3.95e-3 .. 3.99e-3)


def parse_item(s: str):
    """T:nwin:end:shard:arm,arm -> (T, nwin, end, shard, arms); end: one end for every window, or one per window
    joined by "/" (kept as that string)."""
    T, nw, end, shard, arms = s.split(":")
    return int(T), int(nw), (end if "/" in end else int(end)), int(shard), tuple(x for x in arms.split(",") if x)


class P60Case:
    """nwin windows of T rows on one rank of TP4 x kv_shards 2 (KV head 0, the given shard), each a request chunk
    ending at `end` (positions end - T .. end - 1; "e0/e1/..": window w ends at e_w, varlen windows of different
    requests) in the 262,144 bucket: per window its own block table (4,096
    local blocks of one 4,193-block pool), fitted masks (`fitted_selection`, seeded by window) as the front's group
    bias, q and gate; o_proj shared. The 131,072 control runs on the half-0 slices of the same operands (block table
    columns 0 .. 2,047, groups 0 .. 16,383): the 131k bucket's back on the same rows when end <= 131,072."""

    def __init__(self, T, nwin, end, shard, arms, dev):
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        C = P60_C
        self.T, self.nwin, self.end, self.shard_i, self.arms = T, nwin, end, shard, arms
        ends = [int(x) for x in end.split("/")] if isinstance(end, str) else [end] * nwin
        assert len(ends) == nwin, (end, nwin)
        if "u131" in arms and max(ends) > C // 2:
            raise ValueError(f"u131 needs end <= {C // 2}, got {end}")
        LB, NL = C // (Q.BLOCK_SIZE * SHARDS), C // (Q.RATIO * SHARDS)
        self.LB, self.NL = LB, NL
        nblk = LB + 97
        g = torch.Generator().manual_seed(T * 7 + nwin + sum(ends) // nwin + shard)
        cache = Q.new_cache(nblk, 1)
        self.k = (torch.randn(cache["k"].shape, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        self.v = torch.randn(cache["v"].shape, generator=g).to(torch.bfloat16).to(dev)
        del cache
        lbt = torch.stack([torch.randperm(nblk - 1, generator=g)[:LB] + 1 for _ in range(nwin)]).to(torch.int32)
        pos = torch.stack([torch.arange(e - T, e, dtype=torch.int32) for e in ends])           # [nwin, T]
        sh = torch.tensor([shard], dtype=torch.int64)
        gb = torch.stack([UP.group_bias_ks(UP.fitted_selection(T, e, shard, SHARDS, NL, seed=11 + 101 * w),
                                           pos[w:w + 1], sh, SHARDS) for w, e in enumerate(ends)])  # [nwin, T, NL]
        self.union_host = [[int(((gb[0, t:t + 10, h * NL // 2:(h + 1) * NL // 2]) == 0).any(0).sum())
                            for t in range(0, T, 10)] for h in (0, 1)]                        # window 0's unions
        q = (torch.randn(nwin, T, HL, D, generator=g) * 2.0).to(torch.bfloat16)
        gate = torch.randn(nwin, T, HL, D, generator=g).to(torch.bfloat16)
        o_w = (torch.randn(HIDDEN, HL * D, generator=g) * 0.02).to(torch.bfloat16)
        self.full = tuple(t.to(dev) for t in (q, gate, gb, pos, lbt, sh, o_w))
        self.half0 = (gb[:, :, :NL // 2].contiguous().to(dev), lbt[:, :LB // 2].contiguous().to(dev))
        self.w0 = tuple(t.to(dev) for t in (q[0], gb[0], pos[0], lbt[0:1], gate[0]))       # window 0 (attr)

    def key(self):
        return f"{self.T}x{self.nwin}@{self.end}:s{self.shard_i}"

    def args(self, arm):
        q, gate, gb, pos, lbt, sh, o_w = self.full
        if arm == "u131":
            gb, lbt = self.half0
        return (q, gate, gb, self.k, self.v, pos, lbt, sh, o_w)

    def regions(self):
        """{arm: compiled window back} for the case's region arms."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        nwin = self.nwin
        ag = lambda t: torch.cat([t] * SHARDS, 0)  # noqa: E731 - single-rank stand-ins (shapes only)
        rs = lambda t: t[: t.shape[0] // SHARDS] * 1.0  # noqa: E731

        def at(impl):
            def back(q, gate, gb, k, v, pos, lbt, shard, o_w):
                c = {"k": k, "v": v}
                return torch.cat([S.prefill_back(q[w], gate[w], gb[w:w + 1], None, c, pos[w], lbt[w], shard, o_w,
                                                 ag=ag, rs=rs, attn_impl=impl) for w in range(nwin)], 0)
            return back
        impls = {"u131": "union_pd", "s262": "auto"}  # (u262, j235's one-region form: no longer served anywhere)
        fns = {a: rt.compile(at(impls[a])) for a in impls if a in self.arms}
        if "d262" in self.arms:
            fns["d262"] = self.split_back(ag, rs)
        if "e262" in self.arms:
            fns["e262"] = self.engine_split_back(ag, rs)
        return fns

    def engine_split_back(self, ag, rs):
        """e262, the engine's split back (plan 60, what program.py's `back_split_stages` runs per window):
        `qsa_sharded.prefill_back_h0` (q gather + half 0's kernels) in one region, `prefill_back_h1` (half 1's
        kernels, the join, the cross-shard merge, o_proj) in a second, per window: 8 launches at 4 x 512; outputs per
        window, last window first (the caller's wait reads the latest execution)."""
        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        def h0(q, gb, k, v, pos, lbt, shard):
            return S.prefill_back_h0(q, gb, {"k": k, "v": v}, pos, lbt, shard, ag=ag)

        def h1(q12, o0, m0, l0, gate, gb, k, v, pos, lbt, shard, o_w):
            return S.prefill_back_h1(q12, o0, m0, l0, gate, gb, {"k": k, "v": v}, pos, lbt, shard, o_w, ag=ag, rs=rs)

        f0, f1 = rt.compile(h0), rt.compile(h1)

        def back(q, gate, gb, k, v, pos, lbt, shard, o_w):
            outs = [f1(*f0(q[w], gb[w:w + 1], k, v, pos[w], lbt[w], shard), gate[w], gb[w:w + 1], k, v, pos[w],
                       lbt[w], shard, o_w) for w in range(self.nwin)]
            return tuple(reversed(outs))
        return back

    def split_back(self, ag, rs):
        """d262, plan 60's fallback form (j231's "da"): per window two regions (NEFFs), half 0's kernels, then half
        1's + merge_halves + the scan's merge + the output tail; outputs per window, last window first (the caller's
        wait reads the latest execution)."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        T, LBh, NLh, NL = self.T, self.LB // 2, self.NL // 2, self.NL
        kw = dict(variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB)

        def half0(q, gb, k, v, pos, lbt, shard):
            g = gb.reshape(T, NL).to(torch.bfloat16)
            return UP.union_kernel_outputs(S._gather_q(q, ag), k, v, lbt.view(1, -1)[:, :LBh], pos.view(1, T),
                                           g[:, :NLh], shard, SHARDS, S.UNION_PD_KT, **kw)

        def half1(q, gate, gb, k, v, pos, lbt, shard, o_w, o0, m0, l0):
            g = gb.reshape(T, NL).to(torch.bfloat16)
            h1 = UP.union_kernel_outputs(S._gather_q(q, ag), k, v, lbt.view(1, -1)[:, LBh:],
                                         pos.view(1, T) - Q.BLOCK_SIZE * SHARDS * LBh, g[:, NLh:], shard, SHARDS,
                                         S.UNION_PD_KT, **kw)
            o, m, l_ = UP.merge_halves(o0, m0, l0, *h1)
            attn = UP.union_merge(o, m, l_, T, ag, rs, q.dtype).view(T, *q.shape[1:])
            return Q.qsa_output(attn, gate, o_w)

        f0, f1 = rt.compile(half0), rt.compile(half1)

        def back(q, gate, gb, k, v, pos, lbt, shard, o_w):
            outs = [f1(q[w], gate[w], gb[w:w + 1], k, v, pos[w], lbt[w], shard, o_w,
                       *f0(q[w], gb[w:w + 1], k, v, pos[w], lbt[w], shard)) for w in range(self.nwin)]
            return tuple(reversed(outs))
        return back

    def pieces(self):
        """{piece: compiled fn} of window 0's back in pieces (the engine's build: UNION_PD_KT / _VARIANT / _OOB)."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

        T, LBh, NLh = self.T, self.LB // 2, self.NL // 2
        K = UP.union_kernels()
        ag = lambda t: torch.cat([t] * SHARDS, 0)  # noqa: E731
        rs = lambda t: t[: t.shape[0] // SHARDS] * 1.0  # noqa: E731

        def glue_at(h):
            def glue(q, gb, pos, lbt, shard):
                q12 = S._gather_q(q, ag)
                if h == 0:
                    return UP.union_glue(q12, lbt[:, :LBh], pos.view(1, T), gb[:, :NLh], shard, SHARDS)
                return UP.union_glue(q12, lbt[:, LBh:], pos.view(1, T) - Q.BLOCK_SIZE * SHARDS * LBh, gb[:, NLh:],
                                     shard, SHARDS)
            return glue

        def prep(gb, lb):
            return K["qsa_union_prep_pd"](gb, lb)

        def plan(rec, ucnt, pbase):
            return K["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(SHARDS, S.UNION_PD_KT, rec.device))

        def attn(qx, k, v, recG, metaF, Vf, n):
            return K["qsa_union_attn_pd"](qx, k, v, recG, metaF, Vf, n,
                                          UP.variant_arg(S.UNION_PD_VARIANT, qx.device, S.UNION_PD_OOB))

        def merge(o0, m0, l0, o1, m1, l1):
            return UP.merge_halves(o0, m0, l0, o1, m1, l1)

        def tail(o, m, l_, gate, o_w):
            return Q.qsa_output(UP.union_merge(o, m, l_, T, ag, rs, gate.dtype), gate, o_w)

        fns = {"h0_glue": rt.compile(glue_at(0)), "h1_glue": rt.compile(glue_at(1)), "merge": rt.compile(merge),
               "tail": rt.compile(tail)}
        for name, f in (("prep", prep), ("plan", plan), ("attn", attn)):  # one program per kernel: both halves
            fns[f"h0_{name}"] = fns[f"h1_{name}"] = rt.compile(f)          # run at the same shapes
        return fns

    def run(self, iters, log, which):
        """Yield rows: which "pieces" (attr) or "regions" (u131 / u262 / s262 and their comparisons)."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        def timed(name, fn, a, row):
            t = time.time()
            out = fn(*a)
            rt.wait(out)
            row["first_call_s"] = time.time() - t
            for attempt in range(3):  # j177: a system profile once held 9 of 10 executions
                try:
                    r = rt.device_bench(fn, *a, iters=iters, warm=3)
                    break
                except RuntimeError as e:
                    if "not a multiple of iters" not in str(e) or attempt == 2:
                        raise
                    row.setdefault("profile_retries", []).append(str(e)[:120])
            row.update(device_ms=r["total_median_ms"], p90_ms=r["p90_ms"], launches=len(r["neffs"]),
                       per_launch={k: v["median_ms"] for k, v in r["neffs"].items()})
            shutil.rmtree(r["prof_dir"], ignore_errors=True)
            return out

        if which == "pieces":
            if "attr" not in self.arms:
                return
            fns = self.pieces()
            q, gb, pos, lbt, gate = self.w0
            env = {}
            for name in P60_PIECES:
                row = dict(piece=name)
                try:
                    h, _, part = name.partition("_")
                    if part == "glue":
                        a = (q, gb, pos, lbt, self.full[5])
                    elif part == "prep":
                        a = env[f"{h}_glue"][:2]
                    elif part == "plan":
                        a = (*env[f"{h}_prep"], env[f"{h}_glue"][3])
                    elif part == "attn":
                        a = (env[f"{h}_glue"][2], self.k, self.v, *env[f"{h}_plan"])
                    elif name == "merge":
                        a = (*env["h0_attn"], *env["h1_attn"])
                    else:
                        a = (*env["merge"], gate, self.full[6])
                    env[name] = timed(name, fns[name], a, row)
                    if part == "plan":
                        row.update(PDCase.stream_stats(env[f"{h}_prep"][1], env[name][3], S.UNION_PD_KT))
                except Exception as e:  # noqa: BLE001 - recorded; the next piece still runs
                    row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                    log(f"[{self.key()} {name}] FAILED {row['error']}\n{traceback.format_exc()[-1500:]}")
                yield name, row
            return
        fns = self.regions()
        outs = {}
        for arm in P60_REGIONS:
            if arm not in fns:
                continue
            C = P60_C // 2 if arm == "u131" else P60_C
            row = dict(piece=arm, C=C, impl="union_pd" if arm[0] in "ude" else "auto",
                       dispatch="split" if arm in ("d262", "e262") else
                       "union" if arm[0] == "u" and S.union_pd_ok(C) else "scan",
                       halves=arm in ("d262", "e262"), split=arm in ("d262", "e262"))
            try:
                out = timed(arm, fns[arm], self.args(arm), row)
                outs[arm] = (torch.cat([t.cpu() for t in reversed(out)], 0) if isinstance(out, tuple)
                             else out.cpu())
                if arm in ("u262", "d262", "e262"):  # wall clock: the split form's extra launches
                    w = rt.bench(fns[arm], *self.args(arm), iters=20, warm=3)
                    row.update(wall_ms=w.latency_ms, pipelined_ms=w.pipelined_ms)
            except Exception as e:  # noqa: BLE001
                row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                log(f"[{self.key()} {arm}] FAILED {row['error']}\n{traceback.format_exc()[-1500:]}")
            yield arm, row
        cmp = dict(piece="compare")
        if "u262" in outs and "u131" in outs:  # the layer-level bitwise arm: after o_proj, every window
            a, b = outs["u262"], outs["u131"]
            cmp.update(bitwise_diff=int((a.view(torch.int16) != b.view(torch.int16)).sum()), elements=a.numel(),
                       max_abs=float((a.float() - b.float()).abs().max()))
        if "u262" in outs and "s262" in outs:
            a, b = outs["u262"].float(), outs["s262"].float()
            cmp["u262_vs_s262_rel_l2"] = float((a - b).norm() / b.norm().clamp_min(1e-30))
        if "u131" in outs and "s262" in outs:
            a, b = outs["u131"].float(), outs["s262"].float()
            cmp["u131_vs_s262_rel_l2"] = float((a - b).norm() / b.norm().clamp_min(1e-30))
        if "d262" in outs and "u131" in outs:
            a, b = outs["d262"], outs["u131"]
            cmp["d262_bitwise_diff"] = int((a.view(torch.int16) != b.view(torch.int16)).sum())
        if "d262" in outs and "s262" in outs:
            a, b = outs["d262"].float(), outs["s262"].float()
            cmp["d262_vs_s262_rel_l2"] = float((a - b).norm() / b.norm().clamp_min(1e-30))
        if "d262" in outs and "u262" in outs:
            a, b = outs["d262"], outs["u262"]
            cmp["d262_vs_u262_bitwise_diff"] = int((a.view(torch.int16) != b.view(torch.int16)).sum())
        if "e262" in outs and "u131" in outs:  # the engine's split back: shallow rows bitwise the 131k union
            a, b = outs["e262"], outs["u131"]
            cmp["e262_bitwise_diff"] = int((a.view(torch.int16) != b.view(torch.int16)).sum())
            cmp["elements"] = a.numel()
        if "e262" in outs and "s262" in outs:
            a, b = outs["e262"].float(), outs["s262"].float()
            cmp["e262_vs_s262_rel_l2"] = float((a - b).norm() / b.norm().clamp_min(1e-30))
            cmp["e262_finite"] = bool(torch.isfinite(a).all())
        if "e262" in outs and "d262" in outs:
            a, b = outs["e262"], outs["d262"]
            cmp["e262_vs_d262_bitwise_diff"] = int((a.view(torch.int16) != b.view(torch.int16)).sum())
        if len(cmp) > 1:
            yield "compare", cmp


def p60_rank(rank, world, a, dev, core, beat, log, out_path):
    """The plan 60 suite on one rank: the engine's union self-test at each --p60-self-test T, then this rank's items
    (index % world == rank): every item's pieces, then every item's regions. A self-test failure is written and the
    items still run; the rank then exits non-zero."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

    if not S.union_pd_split(P60_C):
        raise RuntimeError(f"union_pd_split({P60_C}) is False: the engine would run the masked scan at the 262k bucket")
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    failed = []
    for arm, T in ((m, int(x)) for m in a.p60_self_test_arms.split(",") if m
                   for x in a.p60_self_test.split(",") if x.strip()):
        beat(f"p60 union self-test {arm} T {T}")
        t = time.time()
        W = max(1, 2048 // T)  # the engine's windows per step (4 x 512; 2048-row chunks: one)
        row = dict(kind="qsa_union_pd_self_test", suite="p60", impl="union_pd", backend="device", core=core, arm=arm,
                   args=dict(T=T, contexts=[P60_C // 2, P60_C], shards=SHARDS, windows=W if arm == "engine" else 1),
                   device_ms=0.0)
        try:
            if arm == "engine":  # the engine's own startup call: 262k in the split form, the 131k W-window region
                row["stats"] = S.union_pd_self_test(dev, T, (P60_C // 2, P60_C), compile_fn=rt.compile, log=log,
                                                    windows=W)
            else:  # "split" (a region per half, at the module level) / "one" (both halves in one region: fails)
                row["stats"] = UP.union_pd_self_test(dev, ((T, P60_C),), SHARDS, (S.UNION_PD_KT,), rt.compile, log,
                                                     variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB, halves_mode=arm)
        except Exception as e:  # noqa: BLE001 - a mismatch (RuntimeError) or a device error
            log(f"self-test FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            row["error"] = f"{type(e).__name__}: {str(e)[:3000]}"
            failed.append(f"self-test {arm} T {T}")
        row["seconds"] = time.time() - t
        common.write_row(Path(out_path), row)
    items = [parse_item(x) for i, x in enumerate(a.p60_items.split(";")) if x.strip() and i % world == rank]
    cases = []
    for T, nwin, end, shard, arms in items:
        beat(f"p60 case {T}x{nwin}@{end} s{shard} {arms}")
        try:
            cases.append(P60Case(T, nwin, end, shard, arms, dev))
        except Exception as e:  # noqa: BLE001
            log(f"p60 case {T}x{nwin}@{end} FAILED {type(e).__name__}: {e}")
            common.write_row(Path(out_path), dict(kind="qsa_union_pd_p60", piece="case", device_ms=0.0,
                                                  args=dict(T=T, nwin=nwin, end=end, shard=shard),
                                                  error=f"{type(e).__name__}: {str(e)[:500]}"))
    for which in ("pieces", "regions"):
        for case in cases:
            mem0 = device_memory(core)
            for name, row in case.run(a.iters, log, which):
                row.update(kind="qsa_union_pd_p60", backend="device", core=core,
                           args=dict(T=case.T, nwin=case.nwin, end=case.end, shard=case.shard_i, C=P60_C,
                                     layout="tp4_ks2_kvhead0"),
                           unions_w0=dict(mean=[sum(u) / len(u) for u in case.union_host],
                                          max=[max(u) for u in case.union_host]),
                           build=dict(kt=S.UNION_PD_KT, variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB),
                           hbm_case=mem0, hbm_after=device_memory(core), env=common.env_meta(), kernels=kernel_sha())
                row.setdefault("device_ms", 0.0)
                common.write_row(Path(out_path), row)
                beat(f"p60 {case.key()} {name} {row.get('device_ms', 0):.3f} ms {row.get('error', '')[:80]}")
    beat("finished")
    if failed:
        raise RuntimeError(f"union pd self-test failed: {failed}")


# ----------------------------------------------------------------------------- plan 60 diagnostic (after j225)
# j225: every two-half region gave m = l = 4203840.0 (fp32 bits 0x4A804A80, two bf16 GROUP_BIAS = 2^22) in every row:
# one half's whole o / m / l buffer held group-bias bytes, while the simulator passes the same cases bitwise. Each
# item (T:halves_cases name) runs the arms below on one set of self-test operands, the one-pass references first.
P60D_ITEMS = ("512:shallow_s0", "512:deep_s0", "512:straddle_s1", "2048:shallow_s0")
P60D_ARMS = ("dc_bar", "dc_host", "dc_hgb", "db0", "db1", "da", "ctl", "ctlx")
P60D_DOC = {
    "r0": "one-pass NEFF (the self-test's form) on host-split half-0 operands: the reference run of half 0",
    "r1": "one-pass NEFF on host-split half-1 operands (positions - 131072: pbase < 0 / empty unions when shallow)",
    "dc_bar": "D-c: one NEFF, both halves, in-graph column slices (as served), each half's o / m / l through "
              "fusion_barrier before merge_halves",
    "dc_host": "D-c: one NEFF, both halves, bias bits and block table split on the host (no in-graph column slice)",
    "dc_hgb": "D-c: one NEFF, both halves, bias bits split on the host, block table sliced in-graph",
    "db0": "D-b: one NEFF, half 0 only, in-graph column slices of the full-width bias / table",
    "db1": "D-b: one NEFF, half 1 only, in-graph column slices",
    "da": "D-a: one NEFF per piece (glue with the in-graph slices, prep, plan, attention per half), merge on the host",
    "da_dev": "D-a with the merge as its own NEFF",
    "ctl": "control: j225's self-test region (union_kernel_outputs_halves)",
    "ctlx": "control + each half's partials as extra graph outputs (which half holds the bias bytes)",
}
# frozen expectations (job note): r0 / r1 pass the per-half reference at UNION_TOL; da / da_dev, db0 / db1 bitwise
# their one-pass references; dc_host and dc_hgb pass (the bias halves have contiguous producers); dc_bar uncertain;
# ctl / ctlx fail with the bias-byte signature
P60D_EXPECT = {"r0": "pass", "r1": "pass", "da": "pass", "da_dev": "pass", "db0": "pass", "db1": "pass",
               "dc_host": "pass", "dc_hgb": "pass", "dc_bar": "uncertain", "ctl": "fail", "ctlx": "fail"}
BIAS_BITS = 0x4A804A80


def _merge_dense(o0, m0, l0, o1, m1, l1):
    """`merge_halves`' algebra on dense partials o [T, 12, D], m, l [T, 12]."""
    import torch

    c = m0 >= m1
    m = torch.where(c, m0, m1)
    s = torch.exp(torch.where(c, m1 - m0, m0 - m1))
    l = torch.where(c, l0 + s * l1, s * l0 + l1)
    sv = s[..., None]
    o = torch.where(c[..., None], o0 + sv * o1, sv * o0 + o1)
    e = l1 == 0
    return torch.where(e[..., None], o0, o), torch.where(e, m0, m), torch.where(e, l0, l)


def _p60d_judge(out, ref, tol, rows_h, r0=None, want=None) -> dict:
    """Stats of dense partials out = (o, m, l) against the host reference (rm, rl, ro) at tol: pass, the empty-row
    contract, j225's bias-byte count in m; rows_h (positions < C / 2) bitwise against r0; bitwise / rel-L2 against
    want (the expected output: a one-pass run, or the host merge of the two)."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    o, m, l = out
    rm, rl, ro = ref
    st = UP.partials_stats(o, m, l, ro, rm, rl)
    e = ~(rl > 0)
    st["empty_ok"] = bool((m[e] <= -1e28).all()) and float(l[e].abs().sum()) == 0.0 and float(o[e].abs().sum()) == 0.0
    st["pass"] = (all(st[k] <= v for k, v in tol.items()) and st["finite"] and not st["key_rows_differ"]
                  and st["empty_ok"])
    st["bias_bytes_m"] = int((m.contiguous().view(torch.int32) == BIAS_BITS).sum())
    st["bias_bytes_l"] = int((l.contiguous().view(torch.int32) == BIAS_BITS).sum())
    if r0 is not None and bool(rows_h.any()):
        st["shallow_rows"] = int(rows_h.sum())
        st["shallow_bit_diff"] = sum(int((UP._bits_i32(a[rows_h]) != UP._bits_i32(b[rows_h])).sum())
                                     for a, b in zip(out, r0))
        st["pass"] = st["pass"] and st["shallow_bit_diff"] == 0
    if want is not None:
        st["bit_diff_vs_want"] = sum(int((UP._bits_i32(a) != UP._bits_i32(b)).sum()) for a, b in zip(out, want))
        w = want[0] / want[2].clamp_min(1e-30)[..., None]
        k = o / l.clamp_min(1e-30)[..., None]
        ok = want[2] > 0
        st["rel_l2_vs_want"] = float((k - w)[ok].norm() / w[ok].norm().clamp_min(1e-30)) if bool(ok.any()) else 0.0
    return st


def p60_diag_rank(rank, world, a, dev, core, beat, log, out_path):
    """Plan 60's diagnostic: per item (index % world == rank) one set of the self-test's operands (`halves_cases`,
    `halves_selection`, the self-test's pool contents), the one-pass references r0 / r1, then the arms (P60D_DOC)
    in --p60-diag-arms order, each judged against the host fp32 reference (per half at UNION_TOL, two-half at
    HALF_TOL with shallow rows bitwise r0) and against its one-pass expectation. Every arm's error is written and the
    next arm runs."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import gdn as G
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_union_pd as UP

    C, shn = P60_C, SHARDS
    NL, LB = C // (Q.RATIO * shn), C // (Q.BLOCK_SIZE * shn)
    NLh, LBh, H = NL // 2, LB // 2, C // 2
    shift = Q.BLOCK_SIZE * shn * LBh
    kt, kw = S.UNION_PD_KT, dict(variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB)
    K = UP.union_kernels()

    def kout(q, k, v, lb, pos, gb, sh):
        return UP.union_kernel_outputs(q, k, v, lb, pos, gb, sh, shn, kt, **kw)

    def dense(h, T):
        return UP.union_attn_outputs(*h, T)

    def one(q, k, v, lb, pos, bits, sh):
        return dense(kout(q, k, v, lb, pos, UP._unpack_bias(bits), sh), q.shape[0])

    def halves(q, k, v, lb0, lb1, pos, gb0, gb1, sh, barrier=False):
        h0 = kout(q, k, v, lb0, pos, gb0, sh)
        h1 = kout(q, k, v, lb1, pos - shift, gb1, sh)
        if barrier:
            h0, h1 = (tuple(G.fusion_barrier(t) for t in h) for h in (h0, h1))
        return dense(UP.merge_halves(*h0, *h1), q.shape[0])

    def dc_bar(q, k, v, lb, pos, bits, sh):
        gb = UP._unpack_bias(bits)
        return halves(q, k, v, lb[:, :LBh], lb[:, LBh:], pos, gb[:, :NLh], gb[:, NLh:], sh, True)

    def dc_host(q, k, v, lb0, lb1, pos, bits0, bits1, sh):
        return halves(q, k, v, lb0, lb1, pos, UP._unpack_bias(bits0), UP._unpack_bias(bits1), sh)

    def dc_hgb(q, k, v, lb, pos, bits0, bits1, sh):
        return halves(q, k, v, lb[:, :LBh], lb[:, LBh:], pos, UP._unpack_bias(bits0), UP._unpack_bias(bits1), sh)

    def db0(q, k, v, lb, pos, bits, sh):
        return dense(kout(q, k, v, lb[:, :LBh], pos, UP._unpack_bias(bits)[:, :NLh], sh), q.shape[0])

    def db1(q, k, v, lb, pos, bits, sh):
        return dense(kout(q, k, v, lb[:, LBh:], pos - shift, UP._unpack_bias(bits)[:, NLh:], sh), q.shape[0])

    def ctl(q, k, v, lb, pos, bits, sh):
        o, m, l_ = UP.union_kernel_outputs_halves(q, k, v, lb, pos, UP._unpack_bias(bits), sh, shn, kt, **kw)
        return dense((o, m, l_), q.shape[0])

    def ctlx(q, k, v, lb, pos, bits, sh):
        gb, T = UP._unpack_bias(bits), q.shape[0]
        h0 = kout(q, k, v, lb[:, :LBh], pos, gb[:, :NLh], sh)
        h1 = kout(q, k, v, lb[:, LBh:], pos - shift, gb[:, NLh:], sh)
        return dense(UP.merge_halves(*h0, *h1), T) + dense(h0, T) + dense(h1, T)

    def glue_h(h):
        def glue(q, lb, pos, bits, sh):
            gb = UP._unpack_bias(bits)
            if h == 0:
                return UP.union_glue(q, lb[:, :LBh], pos, gb[:, :NLh], sh, shn)
            return UP.union_glue(q, lb[:, LBh:], pos - shift, gb[:, NLh:], sh, shn)
        return glue

    def prep(gb, lb):
        return K["qsa_union_prep_pd"](gb, lb)

    def plan(rec, ucnt, pbase):
        return K["qsa_union_plan_pd"](rec, ucnt, pbase, UP.geom_arg(shn, kt, rec.device))

    def attn(qx, k, v, recG, metaF, Vf, n):
        return K["qsa_union_attn_pd"](qx, k, v, recG, metaF, Vf, n,
                                      UP.variant_arg(S.UNION_PD_VARIANT, qx.device, S.UNION_PD_OOB))

    def merge(o0, m0, l0, o1, m1, l1):
        return UP.merge_halves(o0, m0, l0, o1, m1, l1)

    F = {n: rt.compile(f) for n, f in (("one", one), ("dc_bar", dc_bar), ("dc_host", dc_host), ("dc_hgb", dc_hgb),
                                       ("db0", db0), ("db1", db1), ("ctl", ctl), ("ctlx", ctlx), ("glue0", glue_h(0)),
                                       ("glue1", glue_h(1)), ("prep", prep), ("plan", plan), ("attn", attn),
                                       ("merge", merge))}
    beat("p60 diag: pools")
    cache = Q.new_cache(LB + 97, 1, device=dev)
    dv = {k: cache[k] for k in ("k", "v", "comp")}
    nblk = dv["k"].shape[0]
    S._fill_pools(dv, rt.compile)
    host = {k: dv[k].cpu() for k in ("k", "v")}
    arms = [x for x in a.p60_diag_arms.split(",") if x]
    items = [x for i, x in enumerate(a.p60_diag_items.split(",")) if x.strip() and i % world == rank]
    failed = []
    for it, item in enumerate(items):
        Ts, case = item.split(":")
        T = int(Ts)
        name, start, shi = next(c for c in UP.halves_cases(T, C) if c[0] == case)
        beat(f"p60 diag {item}: operands and host references")
        g = torch.Generator().manual_seed(4242 + T + start)
        shard = torch.tensor([shi], dtype=torch.int64)
        pos = torch.arange(start, start + T, dtype=torch.int64).view(1, T)
        lbt = torch.randint(1, nblk, (1, LB), generator=g, dtype=torch.int32)
        lbt[0, 1::7] = lbt[0, 0]
        lbt[0, LBh - 1] = lbt[0, LBh] = lbt[0, LB - 1] = nblk - 1
        sel = UP.halves_selection(pos, shard, NL, shn, seed=T + C + it)
        gb = UP.group_bias_ks(sel, pos, shard, shn)
        q12 = (torch.randn(T, UP.HQ, Q.HEAD_DIM, generator=g) * 2.0).to(torch.bfloat16)
        Kf = Q.gather_context(host["k"], lbt)[0, :, 0].float()
        Vf = Q.gather_context(host["v"], lbt)[0, :, 0].float()
        Sh = Kf.shape[0] // 2
        ref = UP.sparse_partials_ref(q12, Kf, Vf, gb, pos, shard, shn)
        ref0 = UP.sparse_partials_ref(q12, Kf[:Sh], Vf[:Sh], gb[:, :NLh], pos, shard, shn)
        ref1 = UP.sparse_partials_ref(q12, Kf[Sh:], Vf[Sh:], gb[:, NLh:], pos - shift, shard, shn)
        del Kf, Vf
        bits = UP._pack_mask(gb == 0)
        rows_h = pos.view(T) < H
        d = dict(q=q12.to(dev), sh=shard.to(dev), pos=pos.to(dev), pos1=(pos - shift).to(dev), bits=bits.to(dev),
                 bits0=bits[:, :NL // 16].contiguous().to(dev), bits1=bits[:, NL // 16:].contiguous().to(dev),
                 lb=lbt.to(dev), lb0=lbt[:, :LBh].contiguous().to(dev), lb1=lbt[:, LBh:].contiguous().to(dev))
        k, v = dv["k"], dv["v"]
        base = dict(kind="qsa_union_pd_p60_diag", backend="device", core=core, item=item, case=name, T=T,
                    start=start, shard=shi, C=C, device_ms=0.0,
                    build=dict(kt=kt, variant=S.UNION_PD_VARIANT, oob=S.UNION_PD_OOB),
                    union_mean=[sum(int(sel[t:t + 10, h * NLh:(h + 1) * NLh].any(0).sum()) for t in range(0, T, 10))
                                / len(range(0, T, 10)) for h in (0, 1)])
        out = {}

        def call(arm, fn, *args):
            beat(f"p60 diag {item} {arm}")
            t = time.time()
            try:
                res = fn(*args)
                res = tuple(r.cpu() for r in res)
                return res, None, time.time() - t
            except Exception as e:  # noqa: BLE001 - a device or compile error: write it, run the next arm
                log(f"p60 diag {item} {arm} ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
                return None, f"{type(e).__name__}: {str(e)[:1500]}", time.time() - t

        def emit(arm, st=None, err=None, secs=0.0, **extra):
            row = dict(base, arm=arm, doc=P60D_DOC.get(arm, ""), expect=P60D_EXPECT.get(arm, ""), seconds=secs,
                       **extra)
            if st is not None:
                row["stats"] = st
            if err:
                row["error"] = err
            common.write_row(Path(out_path), row)
            ok = st.get("pass") if st else None
            log(f"p60 diag {item} {arm}: {'PASS' if ok else 'FAIL' if ok is False else 'ERROR'} "
                f"{ {k_: st[k_] for k_ in st if k_ != 'finite'} if st else err}")
            if not ok:
                failed.append(f"{item} {arm}")

        for arm, args, rf in (("r0", (d["q"], k, v, d["lb0"], d["pos"], d["bits0"], d["sh"]), ref0),
                              ("r1", (d["q"], k, v, d["lb1"], d["pos1"], d["bits1"], d["sh"]), ref1)):
            res, err, secs = call(arm, F["one"], *args)
            out[arm] = res
            emit(arm, None if res is None else _p60d_judge(res, rf, UP.UNION_TOL, rows_h), err, secs)
        want = _merge_dense(*out["r0"], *out["r1"]) if out["r0"] and out["r1"] else None
        r0 = out["r0"]
        full = (d["q"], k, v, d["lb"], d["pos"], d["bits"], d["sh"])
        for arm in arms:
            if arm in ("dc_bar", "ctl"):
                res, err, secs = call(arm, F[arm], *full)
                emit(arm, None if res is None else _p60d_judge(res, ref, UP.HALF_TOL, rows_h, r0, want), err, secs)
            elif arm == "dc_host":
                res, err, secs = call(arm, F[arm], d["q"], k, v, d["lb0"], d["lb1"], d["pos"], d["bits0"],
                                      d["bits1"], d["sh"])
                emit(arm, None if res is None else _p60d_judge(res, ref, UP.HALF_TOL, rows_h, r0, want), err, secs)
            elif arm == "dc_hgb":
                res, err, secs = call(arm, F[arm], d["q"], k, v, d["lb"], d["pos"], d["bits0"], d["bits1"], d["sh"])
                emit(arm, None if res is None else _p60d_judge(res, ref, UP.HALF_TOL, rows_h, r0, want), err, secs)
            elif arm in ("db0", "db1"):
                res, err, secs = call(arm, F[arm], *full)
                rf, w = (ref0, out["r0"]) if arm == "db0" else (ref1, out["r1"])
                emit(arm, None if res is None else _p60d_judge(res, rf, UP.UNION_TOL, rows_h, None, w), err, secs)
            elif arm == "ctlx":
                res, err, secs = call(arm, F[arm], *full)
                if res is None:
                    emit(arm, None, err, secs)
                    continue
                emit(arm, _p60d_judge(res[:3], ref, UP.HALF_TOL, rows_h, r0, want), None, secs,
                     half0=_p60d_judge(res[3:6], ref0, UP.UNION_TOL, rows_h, None, out["r0"]),
                     half1=_p60d_judge(res[6:9], ref1, UP.UNION_TOL, rows_h, None, out["r1"]))
            elif arm == "da":
                beat(f"p60 diag {item} da")
                t = time.time()
                try:
                    raw = []
                    for h in (0, 1):
                        gbx, lbx, qx, pbase = F[f"glue{h}"](d["q"], d["lb"], d["pos"], d["bits"], d["sh"])
                        rec, ucnt = F["prep"](gbx, lbx)
                        recG, metaF, Vf_, n = F["plan"](rec, ucnt, pbase)
                        raw.append(F["attn"](qx, k, v, recG, metaF, Vf_, n))
                    mdev = tuple(x.cpu() for x in F["merge"](*raw[0], *raw[1]))
                    raw = [tuple(x.cpu() for x in r) for r in raw]
                    secs = time.time() - t
                except Exception as e:  # noqa: BLE001
                    log(f"p60 diag {item} da ERROR {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
                    emit("da", None, f"{type(e).__name__}: {str(e)[:1500]}", time.time() - t)
                    continue
                emit("da", _p60d_judge(dense(UP.merge_halves(*raw[0], *raw[1]), T), ref, UP.HALF_TOL, rows_h, r0,
                                       want), None, secs,
                     half0=_p60d_judge(dense(raw[0], T), ref0, UP.UNION_TOL, rows_h, None, out["r0"]),
                     half1=_p60d_judge(dense(raw[1], T), ref1, UP.UNION_TOL, rows_h, None, out["r1"]))
                emit("da_dev", _p60d_judge(dense(mdev, T), ref, UP.HALF_TOL, rows_h, r0, want), None, secs)
        del d
    beat("finished")
    if failed:
        log(f"p60 diag: not passing: {failed}")


def summary_p60_diag(rows: list) -> dict:
    """Per item and arm: pass / fail / error against the frozen expectation, with the key statistics."""
    out, verdict = {}, {}
    for r in rows:
        if r.get("kind") != "qsa_union_pd_p60_diag":
            continue
        st = r.get("stats") or {}
        res = "ERROR" if r.get("error") else ("PASS" if st.get("pass") else "FAIL")
        keep = {k: st[k] for k in ("rel_l2", "m_abs", "key_rows_differ", "empty_ok", "bias_bytes_m",
                                   "shallow_bit_diff", "bit_diff_vs_want", "rel_l2_vs_want") if k in st}
        for hk in ("half0", "half1"):
            if hk in r:
                keep[hk] = {k: r[hk][k] for k in ("pass", "bias_bytes_m", "bit_diff_vs_want", "rel_l2") if k in r[hk]}
        if r.get("error"):
            keep["error"] = r["error"][:300]
        out.setdefault(r["item"], {})[r["arm"]] = dict(result=res, expect=r.get("expect"),
                                                       seconds=round(r["seconds"], 1), **keep)
        verdict.setdefault(r["arm"], set()).add(res)
    return {"items": out, "per_arm": {a: sorted(v) for a, v in verdict.items()}}


def summary_p60(rows: list) -> dict:
    """Plan 60's job: (a) the engine's union self-test on every rank (262k shallow rows bitwise, deep rows within
    HALF_TOL); (b) the two-half back (u262), the one-pass union at 131k (u131) and the served scan (s262) per layer
    at 4 x 512 and 1 x 2048 against the frozen predictions; the second-half cost (u262 - u131 at an all-shallow end;
    window 0's half-1 pieces + merge, x nwin); the layer-level bitwise arm; the kill / go lines."""
    st = [r for r in rows if r.get("kind") == "qsa_union_pd_self_test" and r.get("suite") == "p60"]
    P = [r for r in rows if r.get("kind") == "qsa_union_pd_p60"]
    err = [(r["piece"], r["args"], r["error"][:300]) for r in P if r.get("error")]
    by = {}
    for r in P:
        a = r["args"]
        by.setdefault((a["T"], a.get("nwin"), a["end"], a["shard"]), {})[r["piece"]] = r
    out = {"self_test": [], "errors": err, "cases": {}}
    for r in st:
        if "stats" not in r:
            out["self_test"].append((r.get("arm", "one"), r["core"], r["args"]["T"],
                                     "FAILED " + r.get("error", "")[:600]))
            continue
        half = {k: v for k, v in r["stats"].items() if f"x{P60_C}_" in k}
        out["self_test"].append((r.get("arm", "one"), r["core"], r["args"]["T"], dict(
            cases=len(half), bit_diff=sum(v.get("shallow_bit_diff", 0) for v in half.values()),
            shallow_rows=sum(v.get("shallow_rows", 0) for v in half.values()),
            rel_l2_max=max((v["rel_l2"] for v in half.values()), default=None),
            m_abs_max=max((v["m_abs"] for v in half.values()), default=None),
            key_rows_differ=sum(v["key_rows_differ"] for v in half.values()),
            one_pass={k: round(v["rel_l2"], 6) for k, v in r["stats"].items() if f"x{P60_C}_" not in k})))
    lines = []
    for (T, nwin, end, shard), d in sorted(by.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        k = f"{T}x{nwin}@{end}:s{shard}"
        ms = {p: round(r["device_ms"], 4) for p, r in d.items() if not r.get("error") and r.get("device_ms")}
        c = {"ms": ms}
        for p, r in d.items():
            if p in P60_REGIONS:
                c.setdefault("dispatch", {})[p] = (r.get("dispatch"), r.get("halves"),
                                                   round(r.get("first_call_s", 0), 1))
            if "pipelined_ms" in r:
                c.setdefault("wall", {})[p] = dict(latency_ms=round(r["wall_ms"], 3),
                                                   pipelined_ms=round(r["pipelined_ms"], 3), launches=r.get("launches"))
            if "trips_per_program" in r:
                c.setdefault("streams", {})[p] = dict(trips=r["trips_per_program"], run=r["positions_run"],
                                                      union_mean=round(r["union_mean"], 1), union_max=r["union_max"])
        if "compare" in d:
            c["compare"] = {x: v for x, v in d["compare"].items() if x not in ("kind", "args", "env", "kernels",
                                                                                 "hbm_case", "hbm_after", "build",
                                                                                 "unions_w0", "core", "backend")}
        c["unions_w0"] = next(iter(d.values())).get("unions_w0")
        if all(p in ms for p in P60_PIECES):
            h1 = sum(ms[f"h1_{p}"] for p in P60_HALF) + ms["merge"]
            c["half1_pieces_x_nwin"] = round(nwin * h1, 4)
            c["pieces_sum_x_nwin"] = round(nwin * sum(ms[p] for p in P60_PIECES), 4)
        if "u262" in ms and "u131" in ms:
            c["u262_minus_u131"] = round(ms["u262"] - ms["u131"], 4)
        if "u262" in ms and "s262" in ms:
            c["speedup_vs_scan"] = round(ms["s262"] / ms["u262"], 3)
        if "e262" in ms and "s262" in ms:  # the 262k step: 13 QSA backs, the split's launch overhead included
            wall = c.get("wall", {}).get("e262", {}).get("latency_ms")
            over = round(wall - ms["e262"], 4) if wall else None
            c["e262_saves_per_layer"] = round(ms["s262"] - ms["e262"], 4)
            c["e262_step_ms"] = dict(e262=round(P60E_LAYERS * ms["e262"], 2), s262=round(P60E_LAYERS * ms["s262"], 2),
                                     saved=round(P60E_LAYERS * (ms["s262"] - ms["e262"]), 2),
                                     launch_overhead=round(P60E_LAYERS * over, 2) if over is not None else None)
        out["cases"][k] = c
        if T == 512 and nwin == 4 and shard == 1 and end in P60_PRED:
            (ulo, uhi), (slo, shi) = P60_PRED[end]
            if "u262" in ms:
                lines.append((f"u262 4x512 @{end}: predicted {ulo}-{uhi} ms", ms["u262"], ulo <= ms["u262"] <= uhi))
            if "s262" in ms:
                lines.append((f"s262 4x512 @{end}: predicted {slo}-{shi} ms", ms["s262"], slo <= ms["s262"] <= shi))
    arm_ok = {}
    for r in st:
        arm_ok.setdefault(r.get("arm", "one"), []).append("stats" in r)
    for arm, oks in sorted(arm_ok.items()):
        lines.append((f"(a) union self-test, form {arm}, every rank and T (262k: shallow bitwise, deep HALF_TOL)",
                      f"{sum(oks)}/{len(oks)}", bool(oks) and all(oks)))
    cmp = [(k, c["compare"]["bitwise_diff"]) for k, c in out["cases"].items() if "bitwise_diff" in c.get("compare", {})]
    if cmp:
        lines.append(("kill (i): layer-level bitwise u262 vs u131 (differing elements)", cmp,
                      all(v == 0 for _, v in cmp)))
    c180 = out["cases"].get("512x4@180224:s1", {}).get("ms", {})
    if "u262" in c180:
        lines.append(("kill (iv): u262 4x512 @180224 > 16 ms", c180["u262"], c180["u262"] <= 16.0))
        lines.append(("go: u262 4x512 @180224 <= 13.5 ms", c180["u262"], c180["u262"] <= 13.5))
    c245 = out["cases"].get("512x4@245760:s1", {}).get("ms", {})
    if "u262" in c245:
        lines.append(("go: u262 4x512 @245760 <= 14 ms", c245["u262"], c245["u262"] <= 14.0))
    ov = out["cases"].get("512x4@100352:s1", {}).get("u262_minus_u131")
    if ov is not None:
        lines.append(("kill (v): half-1 overhead on all-shallow windows (u262 - u131 @100352) > 6 ms; predicted "
                      "2.5-4.5", ov, ov <= 6.0))
    for k, c in out["cases"].items():
        cm = c.get("compare", {})
        if "d262_bitwise_diff" in cm:
            lines.append((f"d262 layer-level bitwise vs u131 {k} (differing elements)", cm["d262_bitwise_diff"],
                          cm["d262_bitwise_diff"] == 0))
    d180 = out["cases"].get("512x4@180224:s1", {})
    if "d262" in d180.get("ms", {}) and "s262" in d180.get("ms", {}):
        gain = d180["ms"]["s262"] - d180["ms"]["d262"]
        lines.append(("d262 ship line: s262 - d262 4x512 @180224 >= 20 ms per layer", round(gain, 3), gain >= 20.0))
    if any("e262" in c.get("ms", {}) for c in out["cases"].values()):
        out["verdict"] = _p60_ship_lines(out, arm_ok, lines)
        out["lines"] = lines
        return out
    one_ok = all(arm_ok.get("one", [False])) and bool(cmp) and all(v == 0 for _, v in cmp)
    split_ok = all(arm_ok.get("split", [False]))
    out["verdict"] = ("ship one (distinct half-1 entries)" if one_ok else
                      "ship split (separate regions per half)" if split_ok and lines[-1][2] and
                      lines[-1][0].startswith("d262 ship") else "no arm ships")
    out["lines"] = lines
    return out


def _p60_ship_lines(out: dict, arm_ok: dict, lines: list) -> str:
    """The ship job's lines (appended to `lines`) and verdict: (a) the engine's startup self-test on every rank and T
    (262k split: shallow bitwise, deep HALF_TOL; the 131k 4-window region within WINDOWS_TOL); (b) e262 bitwise the
    131k union (u131) on the shallow items, and j235's d262 where both ran; (c) e262 within P60E_VS_SCAN of the
    scan, finite, on every item; per item ms against P60E_PRED; kill (iv) e262 4x512 @184320 > 16 ms, (v) e262 -
    u131 @100352 > 6 ms; any region error (hang / nrta) kills; ship: all of these and s262 - e262 @184320 >= 20 ms
    per layer."""
    ok = []

    def line(name, value, good):
        lines.append((name, value, bool(good)))
        ok.append(bool(good))

    eng = arm_ok.get("engine", [])
    line("(a) engine startup self-test (262k split: shallow bitwise, deep HALF_TOL; 131k 4-window region), every "
         "rank and T", f"{sum(eng)}/{len(eng)}", bool(eng) and all(eng))
    line("(iii) region errors (hang / nrta / compile)", len(out["errors"]), not out["errors"])
    for k, c in out["cases"].items():
        cm, ms = c.get("compare", {}), c.get("ms", {})
        if "e262_bitwise_diff" in cm:
            line(f"(i) e262 layer-level bitwise vs u131 {k} (differing elements)", cm["e262_bitwise_diff"],
                 cm["e262_bitwise_diff"] == 0)
        if "e262_vs_d262_bitwise_diff" in cm:
            line(f"e262 bitwise vs j235's d262 {k}", cm["e262_vs_d262_bitwise_diff"],
                 cm["e262_vs_d262_bitwise_diff"] == 0)
        if "e262_vs_s262_rel_l2" in cm:
            r = cm["e262_vs_s262_rel_l2"]
            line(f"(c) e262 vs s262 rel-L2 {k} <= {P60E_VS_SCAN}", round(r, 6),
                 r <= P60E_VS_SCAN and cm.get("e262_finite", False))
        T, rest = k.split("x", 1)
        nwin, rest = rest.split("@", 1)
        end, shard = rest.rsplit(":s", 1)
        pk = end + (":s0" if shard == "0" and end + ":s0" in P60E_PRED else "")
        if T == "512" and nwin == "4" and pk in P60E_PRED and (shard == "1" or pk.endswith(":s0")):
            (elo, ehi), sp = P60E_PRED[pk]
            if "e262" in ms:
                lines.append((f"e262 {k}: predicted {elo}-{ehi} ms", ms["e262"], elo <= ms["e262"] <= ehi))
            if "s262" in ms and sp:
                lines.append((f"s262 {k}: predicted {sp[0]}-{sp[1]} ms", ms["s262"], sp[0] <= ms["s262"] <= sp[1]))
    c184 = out["cases"].get("512x4@184320:s1", {}).get("ms", {})
    if "e262" in c184:
        line("kill (iv): e262 4x512 @184320 > 16 ms", c184["e262"], c184["e262"] <= 16.0)
    c100 = out["cases"].get("512x4@100352:s1", {}).get("ms", {})
    if "e262" in c100 and "u131" in c100:
        ov = round(c100["e262"] - c100["u131"], 4)
        line("kill (v): second-half overhead on all-shallow windows (e262 - u131 @100352) > 6 ms", ov, ov <= 6.0)
    if "e262" in c184 and "s262" in c184:
        gain = round(c184["s262"] - c184["e262"], 3)
        line("ship line: s262 - e262 4x512 @184320 >= 20 ms per layer", gain, gain >= 20.0)
    else:
        line("ship line: s262 - e262 4x512 @184320 measured", None, False)
    return "ship split (the engine's split back)" if all(ok) else "no ship"


def summary(path: str) -> int:
    """The job's numbers against plan 45's round-2 lines: (i) every self-test passes; (ii) every union_back region
    runs; go: the union back (best KT) <= 7.0 ms per layer at 2048 x 100k (102,400) and <= 7.5 ms at 131k, the scan
    back as the control in the same job. Also: the attention against round 1's (TensorE K^T), the tagged
    confirmation arms (their pieces' outcome and the regions' NEFF flags) and the sim knob: the union back (best KT)
    per layer by context at T 2048."""
    rows = [json.loads(x) for x in open(path) if x.strip()]
    if any(r.get("kind") == "qsa_union_pd_p60_diag" for r in rows):
        print(json.dumps(summary_p60_diag(rows), indent=1))
        return 0
    if any(r.get("kind") == "qsa_union_pd_p60" or r.get("suite") == "p60" for r in rows):
        print(json.dumps(summary_p60(rows), indent=1))
        return 0
    st = [r for r in rows if r.get("kind") == "qsa_union_pd_self_test"]
    P = [r for r in rows if r.get("kind") == "qsa_union_pd_piece" and not r.get("tag")]
    arms = [r for r in rows if r.get("kind") == "qsa_union_pd_piece" and r.get("tag")]
    err = [(r["piece"], r["args"].get("end"), r["args"].get("shard"), r["error"][:200]) for r in P if r.get("error")]

    def key(r):
        a = r["args"]
        return f"{a['T']}x{a['end']}:{a['mask']}:s{a['shard']}"

    by = {}
    for r in P:
        if not r.get("error"):
            by.setdefault(key(r), {})[r["piece"]] = r
    out = {"self_test": [(r["core"], {k: round(v["rel_l2"], 6) for k, v in r["stats"].items()} if "stats" in r
                          else "FAILED " + r.get("error", "")[:400]) for r in st], "errors": err, "cases": {},
           "arms": [(r["tag"], r["piece"], key(r), round(r.get("device_ms", 0.0), 4), r.get("error", "ok")[:160],
                     [n[2] for n in r.get("neffs_new", [])]) for r in arms]}
    lines, knob = [], {}
    for k, d in sorted(by.items()):
        ms = {p: round(r["device_ms"], 4) for p, r in d.items()}
        c = {"ms": ms}
        for p, r in d.items():
            for f in ("us_per_1024_trip_keys", "us_per_1024_union_keys", "gbps_trips", "ms_per_trip"):
                if f in r:
                    c.setdefault(f, {})[p] = round(r[f], 3)
            if "trips_per_program" in r and p.startswith("union_attn_"):
                c.setdefault("streams", {})[p] = dict(trips=r["trips_per_program"], run=r["positions_run"],
                                                      union_mean=round(r["union_mean"], 1), union_max=r["union_max"])
            if "vs_scan_rel_l2" in r:
                c.setdefault("vs_scan", {})[p] = (round(r["vs_scan_rel_l2"], 6), round(r["vs_scan_m_abs"], 6),
                                                  r["vs_scan_key_rows_differ"])
            if "vs_scan_back_rel_l2" in r:
                c.setdefault("vs_scan_back_rel_l2", {})[p] = round(r["vs_scan_back_rel_l2"], 6)
            if "neffs_new" in r:
                c.setdefault("neffs_bound", {})[p] = [n[2] for n in r["neffs_new"]]
        for kt in KTS:
            parts = ("union_glue", "union_prep", f"union_plan_K{kt}", f"union_attn_K{kt}", "union_merge")
            if f"union_back_K{kt}" in ms:
                if all(p in ms for p in parts):
                    c[f"region_minus_pieces_K{kt}"] = round(ms[f"union_back_K{kt}"] - sum(ms[p] for p in parts), 4)
                if "back" in ms:
                    c[f"ratio_K{kt}"] = round(ms[f"union_back_K{kt}"] / ms["back"], 4)
            if f"union_attn_K{kt}" in ms and f"union_attndma_K{kt}" in ms:
                c[f"attndma_vs_served_K{kt}"] = round(ms[f"union_attndma_K{kt}"] / ms[f"union_attn_K{kt}"], 4)
        out["cases"][k] = c
        backs = [(ms[p], p) for p in ms if split_piece(p)[0] in REGIONS]
        if backs and k.startswith("2048x") and ":fitted:" in k:
            best = min(backs)
            knob[int(k.split("x")[1].split(":")[0])] = dict(union_back_ms=best[0], piece=best[1],
                                                            scan_back_ms=ms.get("back"))
    out["sim_knob_ms_per_layer_T2048"] = knob
    lines.append(("(i) self-test on every rank", len(st), bool(st) and all("stats" in r for r in st)))
    nb = [r for r in P if split_piece(r["piece"])[0] in REGIONS]
    lines.append(("(ii) every union_back region runs", len(nb), bool(nb) and not any(r.get("error") for r in nb)))
    for end, go in ((102400, 7.0), (131072, 7.5)):
        if end in knob:
            lines.append((f"go: union back at 2048 x {end} <= {go} ms (best region {knob[end]['piece']}; scan back "
                          f"{knob[end]['scan_back_ms']} ms)", knob[end]["union_back_ms"],
                          knob[end]["union_back_ms"] <= go))
    out["lines"] = lines
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", type=int, default=4, help="cores; the shapes are spread over them")
    ap.add_argument("--pieces", default=",".join(PIECES))
    ap.add_argument("--shapes", default=",".join(SHAPES), help="T:C:end:mask:shard list")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--stall", type=float, default=1500.0, help="seconds without a rank's beat before the group dies")
    ap.add_argument("--exec-timeout", type=int, default=60,
                    help="NEURON_RT_EXEC_TIMEOUT (s) for the ranks: a hung NEFF fails its piece in this long")
    ap.add_argument("--tag", default="", help="a tag field on every row (one job, several invocations)")
    ap.add_argument("--order", default="regions_last", choices=("regions_last", "given"),
                    help="regions_last: every case's other pieces, then the union_back regions; given: as --pieces")
    ap.add_argument("--fillers", type=int, default=0, help="tiny distinct NEFFs to load (and keep) before the cases")
    ap.add_argument("--release", action="store_true",
                    help="regions_last: torch._dynamo.reset() + gc before the regions (a row records the HBM counters)")
    ap.add_argument("--self-test", default="2048:131072,128:65536", help="T:C list for union_pd_self_test ('' skips)")
    ap.add_argument("--self-test-kts", default="1024,2048", help="keys per trip the self-test runs")
    ap.add_argument("--summary", default="", help="print a finished job's rows against the kill lines and exit")
    ap.add_argument("--p60", action="store_true", help="plan 60's suite (the two-half 262k back) instead of the pieces")
    ap.add_argument("--p60-items", default=";".join(P60_ITEMS), help="T:nwin:end:shard:arms items, ';'-separated")
    ap.add_argument("--p60-self-test", default="512,2048", help="T list for the engine's union self-test ('' skips)")
    ap.add_argument("--p60-self-test-arms", default="engine",
                    help="the self-test's forms: engine (qsa_sharded.union_pd_self_test, the engine's startup call: "
                         "262k split + the 131k window region) / split / one (both halves in one region: fails)")
    ap.add_argument("--p60-diag", action="store_true",
                    help="plan 60's diagnostic after j225 (the two-half back's D-a / D-b / D-c on self-test operands)")
    ap.add_argument("--p60-diag-items", default=",".join(P60D_ITEMS), help="T:halves_cases name list")
    ap.add_argument("--p60-diag-arms", default=",".join(P60D_ARMS), help="arms after the one-pass references r0 / r1")
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="seconds after the spawn when the group is stopped (0: none), leaving the summary its time")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if a.ranks not in (1, 2, 4, 8):  # the ranks share a runtime comm root: NRT loads only 1 / 2 / 4 / 8-core worlds
        ap.error(f"--ranks {a.ranks}: use 1, 2, 4 or 8 (j44: 3 ranks failed every load, 'Unsupported topology')")
    cores = common.job_cores(a.ranks)
    if a.exec_timeout > 0:  # the ranks inherit it (the runtime reads it at init)
        os.environ["NEURON_RT_EXEC_TIMEOUT"] = str(a.exec_timeout)
    out = common.out_dir()
    print(json.dumps(dict(bench="qsa_union_pd", cores=cores, args=vars(a), env=common.env_meta(),
                          kernels=kernel_sha())), flush=True)
    hb = Path(common.fresh_tmp("hb_qsaupd_"))
    out_path = out / "qsa_union_pd.jsonl"
    rc = common.spawn_watched(rank_main, cores, (a, str(hb), str(out_path)), hb, a.stall, "qsa_union_pd",
                              deadline_s=a.deadline or None)
    if rc:
        common.write_row(out_path, dict(kind="group_exit", impl="union_pd", args={}, device_ms=0.0,
                                        error=f"rank group exited {rc}" + (" (stall)" if rc == 124 else
                                                                           " (deadline)" if rc == 125 else "")))
    return rc


if __name__ == "__main__":
    common.main_guard(main)
