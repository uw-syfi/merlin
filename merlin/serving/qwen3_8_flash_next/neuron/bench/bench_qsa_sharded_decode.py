"""Device microbenchmark of the sharded QSA decode (TP8, kv_shards 4: profile X / AGENTX_2CHIP) per rank, by region.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.bench_qsa_sharded_decode \
        --B 16,32,64 --ctx 16000,90000,200000 --impls ported

Per-rank shapes of TP rank 0 (KV head 0, shard 0: 3 Q heads, C / 4 own tokens, C / 16 local groups), synthetic data:
random QSA weights of the real shapes (rank 0's TP8 shard), a local pool of 8,193 blocks (profile X's per-rank pool)
filled with random bf16, B rows whose positions sit just below the nominal context `ctx` (bucket C = the smallest
profile-X context bucket >= ctx), each with its own random local block table. The "kv" collectives are in-graph
stand-ins of the same shapes (all-gather = the rank's tensor repeated 4 times, reduce-scatter = chunk 0), so every
region times one rank's device work without the fabric (the collectives are fixed per-layer costs at these sizes).

Impls (`qsa_sharded.decode_front` / `decode_back` options):
  ported  select "nki", scores "torch", attn "torch" (the engine's decode today);
  cfg     select "radix" (radix select kernel + NKI counting threshold), scores / attn "torch";
  new     select "radix", scores "nki" (the masked-scores kernel), attn "nki" (the decode attention kernel).
Regions (each its own compiled NEFF; `runtime.device_bench`, device ms from the NRT system trace):
  front (decode_front: projections + writes + scores + selection), back (decode_back: attention + o_proj),
  scores (torch: comp gather + fp32 indexer scores; nki: the masked values from the scores kernel),
  topk (torch scores: masked values + the local top-512; nki: the local top-512 of the kernel's masked values),
  count (the B-row counting threshold over 2,048 candidates), select (the whole B-row selection from the scores:
  topk + all-gather + count + format), attn (q all-gather + the rank's partials + LSE merge). cfg times front / topk /
  count / select only (its scores, back and attn are ported's). new adds the kernels alone on prebuilt arguments
  (scores_kernel, attn_kernel, topk_kernel: the radix select values kernel).
Before any cfg / new timing one process runs `qsa_sharded.decode_self_test` (the kernels and the radix + NKI counting
selection vs their torch / CPU references at the largest B and C of the run); on a failure cfg / new are not timed and
the job exits non-zero. Its statistics -> $VIBESYS_ARTIFACTS_DIR/qsa_decode_selftest.json.
Provenance: the SHA-256 of every kernel module -> qsa_decode_meta.json (and the self-test record). Every process salts
the persistent NKI cache key (`nki_cache_key.install`; the library keys on the entry function's own source only), so a
kernel whose helper changed compiles afresh.

Workers: one process per core of the job (NEURON_RT_VISIBLE_CORES), shapes dealt round-robin; every worker compiles
and warms its regions in parallel (neuronx-cc in a fresh temp directory), then times them holding a node-wide file lock
(one timed worker at a time). A watchdog stops the job when no worker made progress for --stall seconds and prints
where each one stopped; a worker that dies is reported and the others go on (the job then exits non-zero).
Rows -> $VIBESYS_ARTIFACTS_DIR/qsa_decode_<impl>.jsonl; non-ported impls add a "parity" row per shape (selected sets
and back output against ported on the same data).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

BUCKETS = (16384, 65536, 131072, 262144)  # profile X's sparse context buckets
NBLK = 8193                               # profile X's local blocks per rank
REGIONS = ("front", "back", "scores", "topk", "count", "select", "attn")
# Every NEFF loads collectives, so each process needs its own NEURON_RT_ROOT_COMM_ID (glm5_flash NOTES.md: unset ->
# nrt_load NRT_INVALID; groups ~100 ports apart hung each other): 1000 apart, below the ephemeral range (32768-).
COMM_PORT_BASE = 21000
KERNEL_FILES = ("qsa_sharded_decode_nki.py", "qsa_decode_select_nki.py", "qsa_sharded_count_nki.py", "qsa_sharded.py")


def _rank_env(core: int, slot: int) -> None:
    """One core, its own root comm port (slot 0 .. 9)."""
    os.environ["NEURON_RT_NUM_CORES"] = "1"
    os.environ["NEURON_RT_VISIBLE_CORES"] = str(core)
    os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{COMM_PORT_BASE + 1000 * slot}"


def kernel_sha256() -> dict:
    """SHA-256 of the kernel modules this run compiles (and their launcher): the provenance of every timing."""
    ops = Path(__file__).resolve().parents[1] / "ops"
    return {f: hashlib.sha256((ops / f).read_bytes()).hexdigest() for f in KERNEL_FILES}


def salt_nki_cache_key() -> bool:
    """`nki_cache_key.install()`: the persistent NKI cache key covers the entry's module and the package modules it
    imports, so a kernel whose helper changed compiles afresh. True when the key function is salted."""
    from merlin.serving.qwen3_8_flash_next.neuron.nki_cache_key import install

    return install()


def bucket(ctx: int) -> int:
    for c in BUCKETS:
        if c >= ctx:
            return c
    raise ValueError(f"context {ctx} above the largest bucket {BUCKETS[-1]}")


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


# --------------------------------------------------------------------------------------------- per-rank state
def ag4(x):
    """In-graph stand-in of the KV head's 4-rank all-gather along dim 0 (same shape and dtype)."""
    import torch

    return torch.cat([x, x, x, x], 0)


def rs4(x):
    """In-graph stand-in of the 4-rank sum reduce-scatter along dim 0 (chunk 0)."""
    return x.view(4, -1, *x.shape[1:])[0] * 4


def random_weights(seed=0):
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q

    g = torch.Generator().manual_seed(seed)

    def lin(o, i, scale=1.0):
        return (torch.randn(o, i, generator=g) * (scale / i ** 0.5)).to(torch.bfloat16)

    def ln(n):
        return (torch.randn(n, generator=g) * 0.1).to(torch.bfloat16)

    D, Hd = 2560, Q.HEAD_DIM
    full = {"q_proj": lin(Q.NUM_HEADS * 2 * Hd, D), "k_proj": lin(Q.NUM_KV_HEADS * Hd, D),
            "v_proj": lin(Q.NUM_KV_HEADS * Hd, D), "o_proj": lin(D, Q.NUM_HEADS * Hd), "q_norm": ln(Hd),
            "k_norm": ln(Hd), "idx_qk": lin(Q.IDX_HEADS * Q.IDX_DIM + Q.IDX_DIM, D, 2.0),
            "idx_q_ln": ln(Q.IDX_DIM), "idx_k_ln": ln(Q.IDX_DIM)}
    return Q.shard_qsa_weights(full, 0, 8)


def make_state(B: int, ctx: int, dev, seed: int = 0) -> dict:
    """Host-built inputs of one (B, ctx) shape, moved to `dev`."""
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    C = bucket(ctx)
    g = torch.Generator().manual_seed(seed + 7 * B + ctx)
    cache = Q.new_cache(NBLK, 1)
    for t in cache.values():
        t.copy_((torch.randn(t.shape, generator=g) * 0.5).to(t.dtype))
    LB = C // SH.TOK_PER_SB
    bt = torch.randint(1, NBLK, (B, LB), generator=g, dtype=torch.int32)
    pos = torch.tensor([ctx - 1 - (r * 997) % 4096 for r in range(B)], dtype=torch.int64)
    st = dict(B=B, C=C, ctx=ctx, w=random_weights(), cache=cache, bt=bt, pos=pos,
              x=(torch.randn(B, 2560, generator=g) * 0.5).to(torch.bfloat16),
              tab=Q.make_rope_table(262144 + 2048), gid=SH.gid_table(262144 // 16, 0),
              shard=torch.tensor([0], dtype=torch.int64))
    NL = C // 16
    bits = SH._gid_bits(NL)
    st["cv"] = torch.randn(B, 1, 2048, generator=g) * 3
    st["cg"] = torch.stack([torch.randperm(1 << bits, generator=g)[:2048] for _ in range(B)]).view(B, 1, 2048).float()

    def mv(o):
        if isinstance(o, torch.Tensor):
            return o.to(dev)
        if isinstance(o, dict):
            return {k: mv(v) for k, v in o.items()}
        return o

    return {k: mv(v) for k, v in st.items()}


# --------------------------------------------------------------------------------------------- regions
IMPLS = {"ported": dict(select="nki", scores="torch", attn="torch", regions=REGIONS),
         "cfg": dict(select="radix", scores="torch", attn="torch", regions=("front", "topk", "count", "select")),
         "new": dict(select="radix", scores="nki", attn="nki",
                     regions=REGIONS + ("scores_kernel", "attn_kernel", "topk_kernel"))}


def impl_regions(st: dict, impl: str) -> dict:
    """{region: (fn, args)} of one impl's B-row decode at this shape; inputs of the later regions come from running the
    earlier ones once on the device."""
    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa as Q
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    import torch

    cfg = IMPLS[impl]
    B, C = st["B"], st["C"]
    NL = C // 16
    sel, topk_fn, count_fn = SH.decode_selection(B, cfg["select"])

    def regions_of(name):
        c = IMPLS[name]

        def front_(x, w, cache, tab, pos, bt, shard, gid):
            return SH.decode_front(x, w, cache, tab, pos, bt, shard, ag=ag4, gid_tab=gid, select_impl=c["select"],
                                   scores_impl=c["scores"])

        def back_(q, gate, groups, valid, cache, pos, bt, shard, o_w):
            return SH.decode_back(q, gate, groups, valid, cache, pos, bt, shard, o_w, ag=ag4, rs=rs4,
                                  attn_impl=c["attn"])
        return {"front": front_, "back": back_}
    bits = SH._gid_bits(NL)
    nki_scores = cfg["scores"] == "nki"

    front, back = regions_of(impl)["front"], regions_of(impl)["back"]

    def scores(q_idx, comp, bt, pos, gid):
        if nki_scores:
            return SH.decode_masked_nki(q_idx, comp, bt, pos, gid)
        return Q.indexer_scores(q_idx[:, None], Q.gather_context(comp, bt))

    def topk(sc, pos, gid):
        if nki_scores:
            return topk_fn(sc, SH.K_SEL)
        return topk_fn(SH._mask4(sc, pos.view(-1, 1), gid), SH.K_SEL)

    def count(cv, cg):
        return count_fn(cv, cg, bits)

    def select(sc, pos, shard, gid):
        if nki_scores:
            return SH.select_masked4(sc, pos.view(-1, 1), shard, topk_fn, ag4, count_fn)
        return sel(sc, pos.view(-1, 1), shard, gid, topk_fn, ag4, count_fn)

    def attn(q, cache, bt, pos, groups, valid, shard):
        fn = SH.attention_nki if cfg["attn"] == "nki" else SH.attention
        return fn(q[:, None], cache, bt, pos.view(-1, 1), groups, valid, shard, ag4, rs4)

    cache, w = st["cache"], st["w"]
    fa = (st["x"], w, cache, st["tab"], st["pos"], st["bt"], st["shard"], st["gid"])
    q, gate, groups, valid = rt.compile(front)(*fa)
    if impl != "ported":  # parity with the ported decode on this shape's data: selected sets, back output
        pq, pg, pgr, pva = rt.compile(regions_of("ported")["front"])(*fa)
        ba = (cache, st["pos"], st["bt"], st["shard"], w["o_proj"])
        yp = rt.compile(regions_of("ported")["back"])(pq, pg, pgr, pva, *ba).cpu().float()
        yn = rt.compile(back)(q, gate, groups, valid, *ba).cpu().float()
        sp, sn = SH._selected_sets(pgr.cpu(), pva.cpu()), SH._selected_sets(groups.cpu(), valid.cpu())
        st["parity"] = dict(q_equal=bool(torch.equal(pq.cpu(), q.cpu())), rows=B,
                            rows_equal=sum(a == b for a, b in zip(sp, sn)),
                            back_rel_l2=float((yn - yp).norm() / yp.norm()), back_max_abs=float((yn - yp).abs().max()))
    cos, sin = Q.rope_lookup(st["tab"].cpu(), st["pos"].cpu())
    q_idx, _ = Q.indexer_project(st["x"].cpu(), {k: v.cpu() for k, v in w.items()}, cos, sin)
    q_idx = q_idx.to(st["x"].device)
    gidn = st["gid"][:NL].contiguous()
    sa = (q_idx, cache["comp"], st["bt"], st["pos"], gidn)
    sc = rt.compile(scores)(*sa)
    regs = {
        "front": (front, fa),
        "back": (back, (q, gate, groups, valid, cache, st["pos"], st["bt"], st["shard"], w["o_proj"])),
        "scores": (scores, sa),
        "topk": (topk, (sc, st["pos"], gidn)),
        "count": (count, (st["cv"], st["cg"])),
        "select": (select, (sc, st["pos"], st["shard"], gidn)),
        "attn": (attn, (q, cache, st["bt"], st["pos"], groups, valid, st["shard"])),
    }
    if impl == "new":  # the kernels alone (arguments built beforehand; pools passed as the cache holds them)
        def scores_args(q_idx, bt, pos, gid, comp):
            a = SH.decode_scores_args(q_idx, comp, bt, pos, gid)
            return a[0], a[2], a[3], a[4]

        def attn_args(q, bt, groups, valid, k, v):
            a = SH.decode_attn_args(SH._gather_q(q, ag4), {"k": k, "v": v}, bt, groups, valid)
            return a[0], a[3], a[4], a[5]

        def scores_k(q_idx, comp, bt, gid, og):
            return SH._decode_kernel("scores")[SH.DECODE_PROGRAMS](q_idx, comp, bt, gid, og)

        def attn_k(q12, k, v, lbt, gr, vm):
            return SH._decode_kernel("attn")[SH.DECODE_PROGRAMS](q12, k, v, lbt, gr, vm)

        sq, sb, sg, so = rt.compile(scores_args)(q_idx, st["bt"], st["pos"], gidn, cache["comp"])
        regs["scores_kernel"] = (scores_k, (sq, cache["comp"], sb, sg, so))
        q12, lb, gr, vm = rt.compile(attn_args)(q, st["bt"], groups, valid, cache["k"], cache["v"])
        regs["attn_kernel"] = (attn_k, (q12, cache["k"], cache["v"], lb, gr, vm))

        if "topkv" in SH._DECODE_NKI:  # the radix select values kernel alone
            lnc = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
            x2 = sc.cpu().reshape(B, NL).float().contiguous().to(sc.device)

            def topk_k(x2):
                return SH._DECODE_NKI["topkv"][lnc](x2)

            regs["topk_kernel"] = (topk_k, (x2,))

    return {k: v for k, v in regs.items() if k in cfg["regions"]}


def self_test(core: int, rows: int, n_local: int, out_dir: Path, hb_dir: Path) -> None:
    """Process body: `qsa_sharded.decode_self_test` on one core; exits non-zero on a mismatch or an error."""
    _rank_env(core, 9)
    os.chdir(tempfile.mkdtemp(prefix="qsa_dec_selftest_"))  # neuronx-cc writes its log into the working directory
    beat = Beat(hb_dir, 99)
    beat(f"self-test rows={rows} n_local={n_local}")
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import qsa_sharded as SH

    torch.set_num_threads(2)
    prov = dict(nki_key_salted=salt_nki_cache_key(), kernel_sha256=kernel_sha256())
    try:
        if not prov["nki_key_salted"]:
            raise RuntimeError("the NKI cache key could not be salted: a stale kernel could run")
        stats = SH.decode_self_test(rt.device(0), n_local, rows=rows, compile_fn=rt.compile, log=beat)
        rec = dict(ok=True, rows=rows, n_local=n_local, **stats, **prov)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        rec = dict(ok=False, rows=rows, n_local=n_local, error=repr(e)[:4000],
                   passed=getattr(e, "self_test_stats", {}), **prov)
    (out_dir / "qsa_decode_selftest.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("SELFTEST " + json.dumps(rec), flush=True)
    beat("self-test done")
    sys.exit(0 if rec["ok"] else 1)


# --------------------------------------------------------------------------------------------- workers
class Beat:
    def __init__(self, hb_dir: Path, wid: int):
        self.path = hb_dir / f"w{wid}"

    def __call__(self, msg: str) -> None:
        self.path.write_text(f"{time.time():.0f} {msg}\n")
        print(f"[w{self.path.name[1:]}] {msg}", flush=True)


def worker(wid: int, core: int, items: list, a, hb_dir: Path, out_dir: Path, lock_path: Path) -> None:
    _rank_env(core, wid)
    os.chdir(tempfile.mkdtemp(prefix=f"qsa_dec_w{wid}_"))  # neuronx-cc writes its log into the working directory
    beat = Beat(hb_dir, wid)
    import torch

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt

    torch.set_num_threads(2)
    if not salt_nki_cache_key():
        raise SystemExit(f"[w{wid}] the NKI cache key could not be salted: a stale kernel could run")
    dev = rt.device(0)
    plans = []
    for impl, B, ctx in items:
        beat(f"setup {impl} B={B} ctx={ctx}")
        try:
            st = make_state(B, ctx, dev)
            regs = impl_regions(st, impl)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            _row(out_dir, impl, dict(region="setup", B=B, ctx=ctx, C=bucket(ctx), error=repr(e)[:2000]))
            continue
        if "parity" in st:
            _row(out_dir, impl, dict(region="parity", B=B, ctx=ctx, C=st["C"], **st["parity"]))
        for name in a.regions or list(regs):
            if name not in regs:
                continue
            fn, args = regs[name]
            beat(f"compile {impl} {name} B={B} ctx={ctx}")
            try:
                cf = rt.compile(fn)
                rt.wait(cf(*args))
                plans.append((impl, B, ctx, st["C"], name, cf, args))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                _row(out_dir, impl, dict(region=name, B=B, ctx=ctx, C=st["C"], error=repr(e)[:2000]))
    beat(f"compiled {len(plans)} regions; waiting for the timing lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        for impl, B, ctx, C, name, cf, args in plans:
            beat(f"time {impl} {name} B={B} ctx={ctx}")
            try:
                r = rt.device_bench(cf, *args, iters=a.iters, warm=a.warm)
                ms = r["total_median_ms"]
                _row(out_dir, impl, dict(region=name, B=B, ctx=ctx, C=C, device_ms=ms, p90_ms=r["p90_ms"],
                                         launches=len(r["neffs"]), iters=a.iters, core=core))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                _row(out_dir, impl, dict(region=name, B=B, ctx=ctx, C=C, error=repr(e)[:400]))
        fcntl.flock(lf, fcntl.LOCK_UN)
    beat("done")


def _row(out_dir: Path, impl: str, row: dict) -> None:
    row = dict(impl=impl, **row)
    with open(out_dir / f"qsa_decode_{impl}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW " + json.dumps(row), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", default="16,32,64")
    ap.add_argument("--ctx", default="16000,90000,200000")
    ap.add_argument("--impls", default="ported")
    ap.add_argument("--regions", default="", help="comma list; default: every region of each impl")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stall", type=float, default=2400.0)
    a = ap.parse_args()
    a.regions = [r for r in a.regions.split(",") if r]
    cores = [int(c) for c in _cores(os.environ.get("NEURON_RT_VISIBLE_CORES", "0"))]
    out_dir = Path(os.environ.get("VIBESYS_ARTIFACTS_DIR") or "qsa_decode_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(argv=sys.argv[1:], kernel_sha256=kernel_sha256())
    (out_dir / "qsa_decode_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("META " + json.dumps(meta), flush=True)
    impls = a.impls.split(",")
    work = Path(tempfile.mkdtemp(prefix="qsa_dec_"))
    hb = work / "hb"
    hb.mkdir()
    lock = work / "time.lock"
    ctx = mp.get_context("spawn")
    rc = 0
    if any(i != "ported" for i in impls):  # the new kernels' device self-test before any of their timings
        p = ctx.Process(target=self_test, args=(cores[0], max(_ints(a.B)), bucket(max(_ints(a.ctx))) // 16, out_dir, hb))
        p.start()
        p.join(timeout=a.stall)
        if p.exitcode is None:
            p.kill()
            print(f"[watchdog] STALL: the self-test made no progress for {a.stall:.0f} s: "
                  f"{(hb / 'w99').read_text().strip() if (hb / 'w99').exists() else 'no beat'}", flush=True)
        if p.exitcode != 0:
            print(f"self-test failed (exit {p.exitcode}): timing ported only", flush=True)
            impls, rc = [i for i in impls if i == "ported"], 1
    items = [(impl, B, ctx_) for ctx_ in sorted(_ints(a.ctx), reverse=True) for B in sorted(_ints(a.B), reverse=True)
             for impl in impls]
    nw = max(1, min(a.workers, len(cores), len(items)))
    deal = [items[i::nw] for i in range(nw)]
    print(f"cores {cores}; {len(items)} shape items over {nw} workers; regions {a.regions or 'all'}", flush=True)
    procs = [ctx.Process(target=worker, args=(i, cores[i], deal[i], a, hb, out_dir, lock)) for i in range(nw)]
    t0 = time.time()
    for p in procs:
        p.start()
    try:
        failed = set()
        while any(p.exitcode is None for p in procs):
            time.sleep(5)
            for i, p in enumerate(procs):
                if p.exitcode not in (None, 0) and i not in failed:  # the others keep their rows: no stop
                    failed.add(i)
                    rc = 1
                    print(f"[watchdog] worker {i} exited with {p.exitcode}; "
                          f"{(hb / f'w{i}').read_text().strip() if (hb / f'w{i}').exists() else 'no beat'}", flush=True)
            beats = [f for f in hb.iterdir()]
            newest = max([f.stat().st_mtime for f in beats] or [t0])
            if time.time() - newest > a.stall:
                rc = 124
                print(f"[watchdog] STALL: no progress for {time.time() - newest:.0f} s; last beat per worker:", flush=True)
                for f in sorted(beats):
                    print(f"  {f.name}: {f.read_text().strip()}", flush=True)
                break
    finally:
        for p in procs:
            if p.exitcode is None:
                p.terminate()
            p.join(timeout=30)
            if p.exitcode is None:
                p.kill()
    print(f"done rc={rc} after {time.time() - t0:.0f} s", flush=True)
    return rc


def _cores(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.append(int(part))
    return out


if __name__ == "__main__":
    sys.exit(main())
