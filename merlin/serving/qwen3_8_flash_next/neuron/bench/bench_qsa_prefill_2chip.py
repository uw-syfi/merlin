"""The sharded QSA prefill mixer (ops/qsa_sharded.py: front | back) of ONE rank of AGENTX_2CHIP's layout (TP8,
kv_shards 4: rank 0 = KV head 0, shard 0), piece by piece: where a QSA layer's prefill time goes.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_prefill_2chip [--ranks 4]

Each piece is its own compiled program on one logical core, timed on device (NRT system profile, `rt.device_bench`),
with the driver's device-memory counters after its first call. The KV-scope / TP collectives are single-rank
stand-ins of the right shapes (all-gather = 4 / 8 copies, reduce-scatter = the first quarter): the pieces' compute
and memory traffic without the communication, which the engine-level bench (bench_prefill_2chip) times. Synthetic
BF16 layer weights (probe_2chip/synth.py) and random pools: every piece's cost is data-independent (static shapes,
fixed loop counts; the masked kernel's key-tile trips depend on the chunk positions only).

Pieces, per (T, C bucket, chunk end):
  front          prefill_front as served (scores materialised, select_split, or select_count for (T, C) in
                 SPLIT_OFF)
  project        projections + owner-only k / v / raw writes + compressed keys (_project_write)
  scores         compressed-key gather + fp32 indexer scores [T, C/16]
  select         the selection from scores as served (select_split / select_count -> the group bias, NKI)
  masked         _masked_values [T, C/16]
  topk           the local top-512 (NKI) of T/2 rows (select_split's rows)
  count          count_threshold (torch bisection) on [T/2, 2048] candidates
  count_r16      count_threshold_r16 on the same
  mask_from      _mask_from (torch running count) [T, C/16]
  bias_torch     group_bias(_mask_from(...)): the mask and the back's group bias in torch (before)
  bias_nki       the same bias as one NKI kernel (group_bias_nki, served): bit-checked against bias_torch on the
                 case and by bias_self_test (adversarial ties, open groups) at the case's groups
  back           prefill_back as served (masked NKI attention, merge, o_proj)
  back_prep      everything of attention_masked_nki before the kernel (masked_prep: q gather, K / V gathers, kT)
  prep_kv        the K and V context gathers alone ([S, D] each, as in masked_prep)
  prep_kT        the K gather and its key-tile transpose (kT [nit, D, KB]) alone
  back_kernel    the masked attention kernel alone
  back_merge     the LSE merge + gate + o_proj

Rows -> $VIBESYS_ARTIFACTS_DIR/qsa_prefill_parts.jsonl. Work items are spread over --ranks cores (no collectives).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import common

SHAPES = ((512, 131072, 90112), (2048, 131072, 90112), (512, 262144, 204800), (2048, 262144, 204800),
          (2048, 16384, 16384))
PIECES = ("front", "project", "scores", "select", "masked", "topk", "count", "count_r16", "mask_from", "bias_torch",
          "bias_nki", "back", "back_prep", "prep_kv", "prep_kT", "back_kernel", "back_merge")
SYSFS = "/sys/class/neuron_device/neuron{dev}/neuron_core{pc}/stats/memory_usage/device_mem"
OPS = Path(__file__).resolve().parents[1] / "ops"


def kernel_sha() -> dict:
    """SHA-256 of every NKI kernel module under ops/ (recorded with each result: the runtime's NKI cache keys on the
    entry function's source only, so a helper-only edit would rerun a stale kernel)."""
    import hashlib

    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OPS.glob("*_nki.py"))}


def device_memory(core: int) -> dict:
    """The driver's device-memory counters of logical core `core` (bench_prefill_2chip.device_memory)."""
    out = {}
    for pc in (2 * (core % 4), 2 * (core % 4) + 1):
        d = Path(SYSFS.format(dev=core // 4, pc=pc))
        if not d.is_dir():
            continue
        row = {}
        for c in sorted(d.iterdir()):
            f = c / "total" if c.is_dir() else c
            if f.is_file():
                try:
                    row[c.name] = int(f.read_text().split()[0])
                except (OSError, ValueError, IndexError):
                    pass
        out[f"nc{pc}"] = row
    return out


def _weights():
    """Rank 0's QSA weights (tp 8) of a synthetic layer."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.bench.probe_2chip import synth
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    ck = synth.SyntheticCheckpoint()
    p = "model.language_model.layers.3.self_attn"
    w = {n: ck.get(f"{p}.{n}.weight", torch.bfloat16) for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm",
                                                                 "k_norm")}
    w["idx_qk"] = ck.get(f"{p}.indexer.index_qk_proj.weight", torch.bfloat16)
    w["idx_q_ln"] = ck.get(f"{p}.indexer.q_layernorm.weight", torch.bfloat16)
    w["idx_k_ln"] = ck.get(f"{p}.indexer.k_layernorm.weight", torch.bfloat16)
    return Q.shard_qsa_weights(w, 0, 8)


class Case:
    """Inputs of one (T, C, end) on the device, and every piece as (compiled fn, args)."""

    def __init__(self, T, C, end, dev, w_cpu):
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        self.T, self.C, self.end = T, C, end
        g = torch.Generator().manual_seed(T * 7 + C)
        LB = C // S.TOK_PER_SB                     # local blocks of the bucket
        nb = LB + 1
        cache = Q.new_cache(nb, 1)
        cache["k"].copy_((torch.randn(cache["k"].shape, generator=g) * 0.5).to(torch.bfloat16))
        cache["v"].copy_(torch.randn(cache["v"].shape, generator=g).to(torch.bfloat16))
        cache["raw"].copy_(torch.randn(cache["raw"].shape, generator=g).to(torch.bfloat16))
        cache["comp"].copy_(torch.randn(cache["comp"].shape, generator=g).to(torch.bfloat16))
        self.cache = {k: v.to(dev) for k, v in cache.items()}
        self.w = {k: v.to(dev) for k, v in w_cpu.items()}
        self.lbt = (torch.randperm(LB, generator=g) + 1).to(torch.int32).to(dev)  # local table [C / 128]
        self.pos = torch.arange(end - T, end, dtype=torch.int32).to(dev)
        self.seq_end = torch.tensor([end], dtype=torch.int32).to(dev)
        self.shard = torch.zeros(1, dtype=torch.int64).to(dev)
        self.tp_rank = torch.zeros(1, dtype=torch.int64).to(dev)
        self.rope = Q.make_rope_table(262144 + 2048).to(dev)
        self.x = (torch.randn(T, 2560, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        self.NL = C // 16
        self.split = (T, C) not in S.SPLIT_OFF
        self.rows = T // 2 if self.split else T
        # candidates: random distinct-ish values, gids < 2^gid_bits (the count's cost is data-independent)
        self.cv = torch.randn(1, self.rows, 2048, generator=g).to(dev)
        self.cg = torch.randint(0, C // 4, (1, self.rows, 2048), generator=g).float().to(dev)
        self.bits = S._gid_bits(self.NL)
        self.thr = torch.zeros(1, T, 1).to(dev)                          # mask_from: a threshold inside the values
        self.on = torch.ones(1, T, 1, dtype=torch.bool).to(dev)
        self.quota = torch.ones(1, T, 1).to(dev)
        self.og = S.open_group_local(torch.arange(end - T, end).view(1, T), torch.zeros(1, dtype=torch.int64)).to(dev)

    def pieces(self):
        """{piece: compiled fn}. Every tensor a piece reads or writes is an argument (cache dict and weights
        included), as in the engine's regions; nothing is captured."""
        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        T, split, rows, bits = self.T, self.split, self.rows, self.bits
        ag = lambda t: torch.cat([t] * S.KV_SHARDS, 0)  # noqa: E731 - single-rank stand-ins (shapes only)
        ag_tp = lambda t: torch.cat([t] * 8, 0)  # noqa: E731
        rs = lambda t: t[: t.shape[0] // S.KV_SHARDS] * 1.0  # noqa: E731
        topk_fn = Q._topk_nki_vi

        def front(x, w, c, rope, pos, seq_end, lbt, shard, tp_rank):
            return S.prefill_front(x, w, c, rope, pos, seq_end, lbt, shard, ag=ag,
                                   tp_rank=tp_rank if split else None, ag_tp=ag_tp if split else None)

        def project(x, w, c, rope, pos, seq_end, lbt, shard):
            p = pos.view(1, T)
            return S._project_write(x, w, c, rope, pos, p, lbt.view(1, -1), shard, p < seq_end.view(1, 1),
                                    p[:, 0] // Q.RATIO, T // Q.RATIO + 1, seq_end.view(1))

        def scores(q_idx, comp, lbt):
            return Q.SCORES_IMPLS["torch"](q_idx[None], Q.gather_context(comp, lbt.view(1, -1)))

        def select(sc, pos, shard, tp_rank):
            out = S.selection_output("nki", pos.view(1, T), shard)
            if split:
                return S.select_split(sc, pos.view(1, T), shard, tp_rank, topk_fn, ag, ag_tp, out)
            return S.select_count(sc, pos.view(1, T), shard, topk_fn, ag, out)

        def masked(sc, pos, shard):
            return S._masked_values(sc, pos.view(1, T), shard)

        def topk(m, shard):
            return S._local_candidates(m[:, :rows], shard, topk_fn)

        def count(cv, cg):
            return S.count_threshold(cv, cg, bits)

        def count_r16(cv, cg):
            return S.count_threshold_r16(cv, cg, bits)

        def mask_from(m, thr, on, quota):
            return S._mask_from(m, thr, on, quota)

        def bias_torch(m, thr, on, quota, og):
            return S.group_bias(S._mask_from(m, thr, on, quota), og)

        def bias_nki(m, thr, on, quota, og):
            return S.group_bias_nki(m, thr, on, quota, og)

        def back(q, gate, gm, c, pos, lbt, shard, o_w):
            return S.prefill_back(q, gate, gm, None, c, pos, lbt, shard, o_w, ag=ag, rs=rs)

        def back_prep(q, gm, k_pool, v_pool, pos, lbt, shard):
            return S.masked_prep(q, k_pool, v_pool, lbt.view(1, -1), pos.view(1, T), gm, shard, ag)

        def prep_kv(k_pool, v_pool, lbt):
            lb = lbt.view(1, -1)
            return Q.gather_context(k_pool, lb)[0, :, 0], Q.gather_context(v_pool, lb)[0, :, 0]

        def prep_kT(k_pool, lbt):
            return S.key_tiles(Q.gather_context(k_pool, lbt.view(1, -1))[0, :, 0])

        def back_kernel(qT, kT, vt, gb, prel, nt):
            return S._masked_kernel()[2](qT, kT, vt, gb, prel, nt)

        def back_merge(o, m, l_, gate, o_w):
            out = S._merge(m, l_, o, ag, rs).view(T, -1, Q.HEAD_DIM).to(gate.dtype)
            return Q.qsa_output(out, gate, o_w)

        fns = {k: rt.compile(f) for k, f in dict(
            front=front, project=project, scores=scores, select=select, masked=masked, topk=topk, count=count,
            count_r16=count_r16, mask_from=mask_from, bias_torch=bias_torch, bias_nki=bias_nki, back=back,
            back_prep=back_prep, prep_kv=prep_kv, prep_kT=prep_kT, back_kernel=back_kernel,
            back_merge=back_merge).items()}
        return fns

    def run(self, names, iters, log):
        """Yield (piece, row) per requested piece. A piece's inputs come from the compiled upstream pieces (no eager
        op touches a device tensor); the counting / mask inputs are made on the host."""
        import shutil

        import torch

        from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
        from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as S

        fns = self.pieces()
        c, w = self.cache, self.w
        env = {}

        def need(name):
            if name not in env:
                if name == "proj":
                    env[name] = fns["project"](self.x, w, c, self.rope, self.pos, self.seq_end, self.lbt, self.shard)
                elif name == "scores":
                    env[name] = fns["scores"](need("proj")[2], c["comp"], self.lbt)
                elif name == "masked":
                    env[name] = fns["masked"](need("scores"), self.pos, self.shard)
                elif name == "gmask":
                    env[name] = fns["select"](need("scores"), self.pos, self.shard, self.tp_rank)
                elif name == "prep":
                    env[name] = fns["back_prep"](need("proj")[0], need("gmask"), c["k"], c["v"], self.pos, self.lbt,
                                                 self.shard)
                elif name == "kern":
                    env[name] = fns["back_kernel"](*need("prep"))
                rt.wait(env[name])
            return env[name]

        args = {
            "front": lambda: (self.x, w, c, self.rope, self.pos, self.seq_end, self.lbt, self.shard, self.tp_rank),
            "project": lambda: (self.x, w, c, self.rope, self.pos, self.seq_end, self.lbt, self.shard),
            "scores": lambda: (need("proj")[2], c["comp"], self.lbt),
            "select": lambda: (need("scores"), self.pos, self.shard, self.tp_rank),
            "masked": lambda: (need("scores"), self.pos, self.shard),
            "topk": lambda: (need("masked"), self.shard),
            "count": lambda: (self.cv, self.cg),
            "count_r16": lambda: (self.cv, self.cg),
            "mask_from": lambda: (need("masked"), self.thr, self.on, self.quota),
            "bias_torch": lambda: (need("masked"), self.thr, self.on, self.quota, self.og),
            "bias_nki": lambda: (need("masked"), self.thr, self.on, self.quota, self.og),
            "back": lambda: (need("proj")[0], need("proj")[1], need("gmask"), c, self.pos, self.lbt, self.shard,
                             w["o_proj"]),
            "back_prep": lambda: (need("proj")[0], need("gmask"), c["k"], c["v"], self.pos, self.lbt, self.shard),
            "prep_kv": lambda: (c["k"], c["v"], self.lbt),
            "prep_kT": lambda: (c["k"], self.lbt),
            "back_kernel": lambda: need("prep"),
            "back_merge": lambda: (*need("kern"), need("proj")[1], w["o_proj"]),
        }
        for name in names:
            row = dict(piece=name)
            try:
                a = args[name]()
                t = time.time()
                out = fns[name](*a)
                rt.wait(out)
                row["first_call_s"] = time.time() - t
                if name == "bias_nki":  # bit-check against the torch bias, then the adversarial self-test
                    ref = fns["bias_torch"](*a)
                    row["bit_equal"] = bool(torch.equal(out.cpu(), ref.cpu()))
                    try:
                        S.bias_self_test(self.x.device, self.NL, rows=(128, 512, self.T), compile_fn=rt.compile)
                        row["self_test"] = "pass"
                    except Exception as e:  # noqa: BLE001 - recorded
                        row["self_test"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
                r = rt.device_bench(fns[name], *a, iters=iters, warm=3)
                row.update(device_ms=r["total_median_ms"], p90_ms=r["p90_ms"], launches=len(r["neffs"]),
                           per_launch={k: v["median_ms"] for k, v in r["neffs"].items()})
                shutil.rmtree(r["prof_dir"], ignore_errors=True)
            except Exception as e:  # noqa: BLE001 - recorded; the next piece still runs
                row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                log(f"[{self.T}x{self.C} {name}] FAILED {row['error']}\n{traceback.format_exc()[-1500:]}")
            yield name, row


def rank_main(rank: int, world: int, pack) -> None:
    a, hb_dir, out_path = pack
    beat = common.Beat(hb_dir, rank)
    beat("start")
    os.chdir(common.fresh_tmp(f"ncc_qsa_r{rank}_"))
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    core = int(os.environ["NEURON_RT_VISIBLE_CORES"])
    dev = rt.device(0)
    w = _weights()
    names = [p for p in a.pieces.split(",") if p]
    shapes = [tuple(int(v) for v in x.split(":")) for x in a.shapes.split(",") if x.strip()]
    items = [s for i, s in enumerate(shapes) if i % world == rank]

    def log(msg):
        print(f"[rank {rank}] {msg}", flush=True)

    for T, C, end in items:
        beat(f"case T={T} C={C} end={end}")
        try:
            case = Case(T, C, end, dev, w)
        except Exception as e:  # noqa: BLE001
            log(f"case {T}x{C} FAILED {type(e).__name__}: {e}")
            continue
        mem0 = device_memory(core)
        for name, row in case.run(names, a.iters, log):
            row.update(kind="qsa_prefill_piece", impl="engine_ops", backend="device", core=core,
                       args=dict(T=T, C=C, end=end, layout="tp8_ks4_rank0", split=case.split,
                                 rows_selected=case.rows, gid_bits=case.bits),
                       hbm_case=mem0, hbm_after=device_memory(core), env=common.env_meta(), kernels=kernel_sha())
            row.setdefault("device_ms", 0.0)
            common.write_row(Path(out_path), row)
            beat(f"T={T} C={C} {name} {row.get('device_ms', 0):.3f} ms {row.get('error', '')[:80]}")
        del case
    beat("finished")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", type=int, default=4, help="cores; the shapes are spread over them")
    ap.add_argument("--pieces", default=",".join(PIECES))
    ap.add_argument("--shapes", default=",".join(f"{T}:{C}:{e}" for T, C, e in SHAPES), help="T:C:end list")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--stall", type=float, default=3600.0)
    a = ap.parse_args()
    if a.ranks not in (1, 2, 4, 8):  # the ranks share a runtime comm root: NRT loads only 1 / 2 / 4 / 8-core worlds
        ap.error(f"--ranks {a.ranks}: use 1, 2, 4 or 8 (j44: 3 ranks failed every load, 'Unsupported topology')")
    cores = common.job_cores(a.ranks)
    out = common.out_dir()
    print(json.dumps(dict(bench="qsa_prefill_2chip", cores=cores, args=vars(a), env=common.env_meta(),
                          kernels=kernel_sha())), flush=True)
    hb = Path(common.fresh_tmp("hb_qsa_"))
    out_path = out / "qsa_prefill_parts.jsonl"
    rc = common.spawn_watched(rank_main, cores, (a, str(hb), str(out_path)), hb, a.stall, "qsa_prefill")
    if rc:
        common.write_row(out_path, dict(kind="group_exit", impl="engine_ops", args={}, device_ms=0.0,
                                        error=f"rank group exited {rc}" + (" (stall)" if rc == 124 else "")))
    return rc


if __name__ == "__main__":
    common.main_guard(main)
