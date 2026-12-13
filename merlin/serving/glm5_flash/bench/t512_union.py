"""glm-agentx-uc-c32 plan 1: on-device A/B of the T 512 whole-block layout (`dsa.block_dup_rows`: the fused rows_t
front on one 128-row block per rank, the row-packed union attention) against the strided row split it replaces (PR #67's
union form), and the control without the union / fused front ("off"). Device only (Trainium2, LNC2).

  selftest (rung 2; 8 cores = one TP group, the real collectives):
    python -m merlin.serving.glm5_flash.bench.t512_union selftest --out DIR
  Layer 3's DSA attention region (`selftest._t512_union_region`, the engine's prefill DSA call) on every rank of a CP-8
  striped arena on the served path (the union form and the fused front), 512 x {131k, 262k, 393k, 524k, 1M} at the bucket's deepest chunk (14 padding rows)
  and at a mid-bucket start (all rows valid): y of the new layout against the old, bitwise; the new layout twice
  (deterministic); its selection the exact top-512 of its own scores (rows 0 / 127 of its block); both layouts against
  an fp32 CPU reference on 9 sampled rows (the device's selection, the post-write context gathered from all ranks);
  the single-layer wall time of each layout. Writes DIR/selftest.json; exit 3 if a prediction fails.
  steps (rung 3; 32 cores = one replica of AGENTX_UC_C32):
    python -m merlin.serving.glm5_flash.bench.t512_union steps --out DIR
  Three arms, each its own 32-rank engine (the profile's, no self-test), selected in the rank process by `ARMS`
  (`select_arm`: dsa's internal reference selectors, no environment flag): "off" (`dsa.PREFILL_UNION` and
  `dsa.PREFILL_FRONT_LONG` False: the scan and the torch front, the served path before the union / front), "old" (the
  union and the fused front, `dsa.PREFILL_BLOCK_DUP` False: the T 512 chunk on the strided row split and PR #67's union
  prep), "new" (the served path since plan 7: the whole-block layout). Each runs the prefill
  steps 512 x {1M, 524k, 393k} as the service's warm-up does (the bucket's deepest chunk on scratch slot 0 in every DP
  group): pass 0 of every shape (compile / load), then passes 1..1+reps; pass 1 is the warm-up's logged "pass 1".
  "off" and "new" also run 2048 x {196k, 131k, 65k} (PR #117's T 2048 row-packed union path in "new"; the T 512
  layout does not touch it, so "old" skips them). Writes DIR/steps.json.

Every rank runs in a fresh temp working directory (neuronx-cc writes its log there) with its own log DIR/<tag>_rNN.log;
a watchdog kills a run whose ranks print nothing for --stall-s seconds (or a run past --timeout-s, or the others once
a rank failed) and says where it stopped."""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MOD = "merlin.serving.glm5_flash.bench.t512_union"
ROOT = str(Path(__file__).resolve().parents[4])
SELFTEST_CONTEXTS = (131072, 262144, 393216, 524288, 1048576)
STEP_CONTEXTS = (1048576, 524288, 393216)
STEP_T2048_CONTEXTS = (196608, 131072, 65536)
STEP_ARMS_T2048 = ("off", "new")  # the arms that also run the T 2048 shapes
# j7 (rank_r0_00.log, the flags off, warm-up pass 1, ms): the flags-off arm must match it within 2%
J7_PASS1_MS = {"512x1048576": 2013.0, "512x524288": 1079.0, "512x393216": 921.0, "2048x196608": 1591.0,
               "2048x131072": 1184.4, "2048x65536": 851.9}
BUCKET_BELOW = {131072: 65536, 196608: 131072, 262144: 196608, 393216: 262144, 524288: 393216, 1048576: 524288}
ROWS = (0, 127, 128, 255, 256, 383, 384, 497, 511)  # sampled chunk rows: 0 / 127 of each block + the deepest chunk's
#   last valid row (497 of 498: its pool open)
# the arms' dsa selectors (`select_arm`): union = dsa.PREFILL_UNION, front_nki = dsa.PREFILL_FRONT_LONG, block_dup =
# dsa.PREFILL_BLOCK_DUP; "new" is the served default
ARMS = {"off": dict(union=False, front_nki=False, block_dup=True),
        "old": dict(union=True, front_nki=True, block_dup=False),
        "new": dict(union=True, front_nki=True, block_dup=True)}
Y_REF_LIMIT = 3e-3  # the plan's prediction: both layouts within rel 3e-3 of the fp32 reference
T0 = time.time()


# ------------------------------------------------------------------------------------------------------- launcher


def _cores(n: int) -> list[int]:
    v = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
    out = []
    for part in filter(None, v.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    out = out or list(range(n))
    if len(out) < n:
        raise SystemExit(f"{n} ranks need {n} cores, NEURON_RT_VISIBLE_CORES={v!r}")
    return out[:n]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tail(p: Path, n: int = 6) -> list[str]:
    try:
        return p.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


def ephemeral_ports() -> tuple[int, int]:
    """The host's ephemeral port range (Linux; the default 32768-60999 elsewhere)."""
    try:
        lo, hi = Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()
        return int(lo), int(hi)
    except (OSError, ValueError):
        return 32768, 60999


def comm_ports(n: int) -> list[int]:
    """NEURON_RT_ROOT_COMM_ID ports of n sequential runs: the service's (`settings.COMM_PORTS`, >= 1000 apart and
    outside the ephemeral range), alternating, so a run never reuses the port the one before it just released. j13:
    roots at 46500 / 48500 (inside 32768-60999) failed the 32-rank bootstrap of the first collective NEFF on one rank
    ("CCOM WARN Unexpected message type ... awaiting root parameters"), 47500 passed: ephemeral sockets of the 32
    ranks can take the bootstrap's ports."""
    from merlin.serving.glm5_flash.service import settings as S

    lo, hi = ephemeral_ports()
    ports = [S.COMM_PORTS[i % len(S.COMM_PORTS)] for i in range(n)]
    assert all(not lo <= p <= hi for p in ports), (ports, lo, hi)
    return ports


def spawn(tag: str, n: int, argv: list[str], env_extra: dict, out: Path, comm_port: int, stall_s: float,
          timeout_s: float) -> dict:
    """Run n rank processes of this module (argv + --rank r --world n --port P), one core each, in fresh temp working
    directories -> {"rc": [...], "stopped": None | why, "seconds"}. Kills every rank on a stall (no rank log grew for
    stall_s), past timeout_s, or 120 s after a rank exited non-zero (the others would wait in a collective)."""
    port = _free_port()
    procs, logs = [], []
    for r, core in enumerate(_cores(n)):
        env = dict(os.environ)
        env.update(env_extra)
        env.update(NEURON_RT_NUM_CORES="1", NEURON_RT_VISIBLE_CORES=str(core), RANK=str(r), WORLD_SIZE=str(n),
                   LOCAL_RANK=str(r), LOCAL_WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   NEURON_RT_ROOT_COMM_ID=f"127.0.0.1:{comm_port}", PYTHONUNBUFFERED="1",
                   PYTHONPATH=os.pathsep.join(filter(None, (ROOT, os.environ.get("PYTHONPATH")))))
        env.setdefault("NEURON_RT_DISABLE_EXECUTION_BARRIER", "1")  # (the service's rank environment)
        env["NEURON_RT_EXEC_TIMEOUT"] = str(max(3600, int(env.get("NEURON_RT_EXEC_TIMEOUT", "0") or 0)))
        env.setdefault("NEURON_LIBTORCH_COMPILATION_TIMEOUT", "7200")
        env.setdefault("NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS", "256")
        env.setdefault("OMP_NUM_THREADS", "4")
        wd = tempfile.mkdtemp(prefix=f"{tag}_r{r}_")
        lp = out / f"{tag}_r{r:02d}.log"
        with open(lp, "wb") as fh:
            procs.append(subprocess.Popen([sys.executable, "-m", MOD, *argv, "--rank", str(r), "--world", str(n),
                                           "--port", str(port)], env=env, cwd=wd, stdin=subprocess.DEVNULL,
                                          stdout=fh, stderr=subprocess.STDOUT))
        logs.append(lp)
    print(f"[{time.time() - T0:8.1f}s] {tag}: {n} ranks on cores {_cores(n)[0]}-{_cores(n)[-1]} (gloo {port}, "
          f"root comm {comm_port})", flush=True)
    t0 = last = time.time()
    sizes, stopped, failed_at = None, None, None
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        s = [lp.stat().st_size if lp.exists() else 0 for lp in logs]
        if s != sizes:
            sizes, last = s, time.time()
        bad = [r for r, p in enumerate(procs) if p.poll() not in (None, 0)]
        if bad and failed_at is None:
            failed_at = time.time()
        if failed_at is not None and time.time() - failed_at > 120:
            stopped = f"rank(s) {bad} exited non-zero"
        elif time.time() - last > stall_s:
            stopped = f"stall: no rank printed for {stall_s:.0f} s"
        elif time.time() - t0 > timeout_s:
            stopped = f"timeout: {timeout_s:.0f} s"
        if stopped:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
    rc = [p.wait() for p in procs]
    secs = round(time.time() - t0, 1)
    print(f"[{time.time() - T0:8.1f}s] {tag}: done in {secs} s, rc {rc}{', STOPPED: ' + stopped if stopped else ''}",
          flush=True)
    if stopped or any(rc):
        for r in sorted(set([0] + [r for r, c in enumerate(rc) if c])):
            print(f"  {tag} rank {r} last lines:", *[f"\n    {ln}" for ln in _tail(logs[r])], flush=True)
    return {"rc": rc, "stopped": stopped, "seconds": secs}


def _init(a):
    """Rank side: the gloo world (CPU collectives) and a logger."""
    import datetime

    import torch
    import torch.distributed as dist

    torch.set_num_threads(4)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{a.port}", rank=a.rank, world_size=a.world,
                            timeout=datetime.timedelta(hours=6))

    def log(*x):
        print(f"[{time.time() - T0:8.1f}s r{a.rank}]", *x, flush=True)

    log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} cwd {os.getcwd()}")
    return log


def select_arm(arm: str) -> dict:
    """Set dsa's prefill path selectors for `arm` (`ARMS`) in this rank process, before any engine or region is built;
    -> the selectors as set."""
    from merlin.serving.glm5_flash.neuron.ops import dsa

    want = ARMS[arm]
    dsa.PREFILL_UNION, dsa.PREFILL_FRONT_LONG, dsa.PREFILL_BLOCK_DUP = (want["union"], want["front_nki"],
                                                                        want["block_dup"])
    return dict(union=dsa.PREFILL_UNION, front_nki=dsa.PREFILL_FRONT_LONG, block_dup=dsa.PREFILL_BLOCK_DUP)


# ---------------------------------------------------------------------------------------------- rung 2: selftest


def _starts(C: int) -> list[tuple[int, int]]:
    """(start, n_valid) of the cases at bucket C: the deepest chunk (14 padding rows), a mid-bucket start (full)."""
    lo = BUCKET_BELOW[C]
    return [(C - 512, 498), ((lo + C) // 2 + 260, 512)]


def _logical(stripes, page: int, cp: int):
    """The ranks' stripes [n, D] (rank order) of a CP-striped arena -> the logical-order arena [cp n, D] (logical
    page k cp + r = rank r's physical page k)."""
    import torch

    n, D = stripes[0].shape
    return torch.stack(stripes).view(cp, n // page, page, D).permute(1, 0, 2, 3).reshape(cp * n, D)


def _gather_stripe(t, world: int):
    """All-gather a bf16 stripe over the gloo world (rank order), through fp32 (exact for bf16; j10: gloo refuses an
    int16 view, "Invalid scalar type")."""
    import torch
    import torch.distributed as dist

    v = t.contiguous().float()
    out = [torch.empty_like(v) for _ in range(world)]
    dist.all_gather(out, v)
    return [o.to(t.dtype) for o in out]


def _reference_rows(rows, x, w_cpu, sel, sc_own, own_rows, post_all, start: int, n_valid: int, C: int, cp: int):
    """fp32 CPU reference of this rank's o_proj partial on the valid sampled rows with the device's selection, and the
    own rows' scores over their visible pools -> ({row: y_ref [4096]}, {row: (scores rel, exact)})."""
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa

    P = C // dsa.KPOOL
    S = dsa.stripe(cp)
    lat = _logical(post_all["lat"], dsa.ARENA_PAGE, cp)[S:S + C]
    pk = _logical(post_all["pk"], dsa.PK_PAGE, cp)[S // dsa.KPOOL:S // dsa.KPOOL + P]
    wo = w_cpu["o"]
    wo = dsa.dequant(wo.w, wo.s, torch.float32) if isinstance(wo, dsa.Fp8W) else wo.float()
    y_ref, s_chk = {}, {}
    for i, t in enumerate(rows):
        if t >= n_valid:
            continue
        pos = start + t
        q, _, q_idx, _, _, wts = dsa.project(x[0, t].view(1, -1), w_cpu)
        pt = torch.tensor([[pos]], dtype=torch.int32)
        tm = dsa.token_mask(sel[i].view(1, 1, P), pt, C)[0, 0]
        idx = tm.nonzero().flatten()
        lsel = lat[idx].float()
        q_lat = torch.einsum("hd,hdr->hr", q[0].float(), w_cpu["w_uk"].float()) * dsa.SCALE
        o = torch.einsum("hr,hvr->hv", torch.softmax(q_lat @ lsel.t(), -1) @ lsel, w_cpu["w_uv"].float())
        y_ref[t] = F.linear(o.reshape(1, -1), wo)[0]
        if t in own_rows:  # the own rows' scores (visible pools) and the exact selection on them
            j = own_rows.index(t)
            nvis = (pos + 1) // dsa.KPOOL
            s_ref = (F.relu(torch.matmul(q_idx.to(torch.bfloat16).float(), pk[:nvis].float().t())
                            * (dsa.IDX_DIM ** -0.5)) * wts[..., None]).sum(1)[0]
            exact = bool(torch.equal(dsa.select_pools(sc_own[j].view(1, 1, P), pt, tie="lift")[0, 0], sel[i]))
            s_chk[t] = (_rel(sc_own[j][:nvis], s_ref), exact)
    return y_ref, s_chk


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    if not bool(a.isfinite().all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def case_record(C: int, start: int, nv: int, rank: int, cp: int, x, w_cpu, y_n, y_n2, y_o, dbg, post_all) -> dict:
    """The checks of one (C, start) case on one rank: y_n / y_n2 the whole-block layout's y (two calls), y_o the
    strided split's, dbg (y, own scores at own-row indices 0 / 127, the pool mask at ROWS) of the whole-block layout's
    debug region, post_all the ranks' post-write stripes -> the record (see the module docstring)."""
    import torch

    from merlin.serving.glm5_flash.neuron.ops import dsa

    y_n, y_n2, y_o = (t.float().reshape(512, -1) for t in (y_n, y_n2, y_o))
    y_d, sc2, selr = dbg
    y_d, sc2, selr = y_d.float().reshape(512, -1), sc2.float(), selr.float() > 0
    blk = rank % (512 // dsa.SPLIT_BLOCK)
    y_ref, s_chk = _reference_rows(ROWS, x, w_cpu, selr, sc2, [blk * 128, blk * 128 + 127], post_all, start, nv, C, cp)
    valid = [t for t in ROWS if t < nv]
    rec = dict(C=C, start=start, n_valid=nv, rank=rank, block=blk, segmented=C > dsa.CP_SEG_FROM_TOKENS,
               bitwise_new_old=bool(torch.equal(y_n[:nv], y_o[:nv])),
               new_old_rel_max=max(_rel(y_n[t], y_o[t]) for t in range(nv)),
               rows_differ=int(sum(not torch.equal(y_n[t], y_o[t]) for t in range(nv))),
               deterministic=bool(torch.equal(y_n, y_n2)),
               debug_equals_prod=bool(torch.equal(y_d[:nv], y_n[:nv])),
               finite=bool(torch.isfinite(y_n[:nv]).all() and torch.isfinite(y_o[:nv]).all()),
               selected=[int(selr[i].sum()) for i, t in enumerate(ROWS) if t < nv],
               exact_own=all(e for _, e in s_chk.values()) and len(s_chk) > 0,
               scores_rel_max=max((r for r, _ in s_chk.values()), default=float("nan")),
               y_new_ref_rel={t: _rel(y_n[t], y_ref[t]) for t in valid},
               y_old_ref_rel={t: _rel(y_o[t], y_ref[t]) for t in valid})
    rec["y_new_ref_rel_max"] = max(rec["y_new_ref_rel"].values())
    rec["y_old_ref_rel_max"] = max(rec["y_old_ref_rel"].values())
    return rec


def selftest_worker(a) -> None:
    import functools

    import torch
    import torch.distributed as dist

    log = _init(a)
    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import common as Cm
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference.config import TextConfig
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST

    flags = select_arm("new")  # the served path
    assert dsa.prefill_long_kernels(), "the union / fused-front kernels need nki and libtorch_neuronx_lite"
    log(f"served path {flags}")
    cp, rank = a.world, a.rank
    E._GROUPS["tp"], E._GROUPS["world"] = E.make_groups(cp, cp, rank)
    dsa.ARENA_CP = cp
    cfg = TextConfig.from_model_dir(os.environ.get("GLM_MODEL_DIR", "/model"))
    w_cpu = dsa.shard_dsa(Checkpoint(cfg.model_dir), ST.LAYER, rank, cp)
    dev = rt.device(0)
    wd = Cm.to_device(w_cpu, dev)
    lay = ST.t512_union_layouts(cp, rank)
    blk = rank % (512 // dsa.SPLIT_BLOCK)
    log(f"layer {ST.LAYER} weights on device; own block {blk}, old rows {lay['rowsplit'][:3]}..")
    recs = []
    for C in a.contexts:
        assert dsa.union_t_on(C) and dsa.block_dup_ok(512, cp), C
        reg = functools.partial(ST._t512_union_region, C=C, ag=E._tp_gather, rs=E._tp_rs)
        fs = {k: rt.compile(reg) for k in lay}
        fd = rt.compile(functools.partial(reg, rows=ROWS))
        for start, nv in _starts(C):
            rt.release_cached()
            t0 = time.time()
            try:
                rec = _selftest_case(a, C, start, nv, cp, rank, x_w=(w_cpu, wd), fs=fs, fd=fd, lay=lay, dev=dev,
                                     log=log, t0=t0)
            except Exception as exc:  # noqa: BLE001 - record it and go on (a symmetric failure: every rank raises)
                import traceback

                log(f"C {C} start {start}: ERROR {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                rec = dict(C=C, start=start, n_valid=nv, rank=rank, error=f"{type(exc).__name__}: {str(exc)[:500]}")
            recs.append(rec)
            allr = [None] * cp
            dist.all_gather_object(allr, recs)
            if rank == 0:
                (Path(a.out) / "selftest.json").write_text(json.dumps([r for rr in allr for r in rr], indent=1))
    log("done")


def _selftest_case(a, C: int, start: int, nv: int, cp: int, rank: int, x_w, fs, fd, lay, dev, log, t0) -> dict:
    """One (C, start) case on this rank: both layouts (the whole-block one twice), the debug region, the gathered
    post-write stripes, `case_record`, then each layout's single-layer wall time."""
    import torch
    import torch.distributed as dist

    from merlin.serving.glm5_flash.neuron import runtime as rt
    from merlin.serving.glm5_flash.service import selftest as ST

    w_cpu, wd = x_w
    inputs = ST.t512_union_case_inputs(C, cp, rank, a.seed + C, start, nv)
    x = inputs[0]
    y = {}
    for k in ("blocks", "rowsplit", "blocks"):  # the new layout twice: deterministic
        yk, post = ST.t512_union_run_layout(fs[k], wd, inputs, lay[k], dev)
        y.setdefault(k, []).append(yk.float().view(512, -1))
        log(f"C {C} start {start}: {k} ran ({time.time() - t0:.0f} s)")
    (y_d, sc2, selr), post = ST.t512_union_run_layout(fd, wd, inputs, lay["blocks"], dev)
    log(f"C {C} start {start}: debug ran ({time.time() - t0:.0f} s)")
    post_all = {k: _gather_stripe(v, cp) for k, v in post.items()}
    rec = case_record(C, start, nv, rank, cp, x, w_cpu, y["blocks"][0], y["blocks"][1], y["rowsplit"][0],
                      (y_d, sc2, selr), post_all)
    del post_all
    rec["check_s"] = round(time.time() - t0, 1)
    log(f"C {C} start {start}: bitwise {rec['bitwise_new_old']} det {rec['deterministic']} exact "
        f"{rec['exact_own']} y_ref rel new {rec['y_new_ref_rel_max']:.2e} old {rec['y_old_ref_rel_max']:.2e} "
        f"scores {rec['scores_rel_max']:.2e}")
    try:  # single-layer wall time of each layout (staged inputs; each call synced); the checks above are kept
        for k in ("blocks", "rowsplit"):
            xs, c, slots, base, st, nvt = inputs
            cd = {kk: v.to(dev, copy=True) for kk, v in c.items()}
            args = (xs.to(dev), wd, cd["lat"], cd["pk"], cd["rik"], cd["rig"], slots.to(dev), base.to(dev),
                    st.to(dev), nvt.to(dev), torch.tensor(lay[k], dtype=torch.int32).to(dev))
            ts = []
            for _ in range(1 + a.reps):
                dist.all_reduce(torch.zeros(1))  # CPU barrier (j11: gloo's dist.barrier() asks the neuron device)
                t1 = time.perf_counter()
                rt.wait(fs[k](*args))
                ts.append((time.perf_counter() - t1) * 1e3)
            rec[f"layer_ms_{k}"] = round(statistics.median(ts[1:]), 2)
            del cd, args
        log(f"C {C} start {start}: layer ms new {rec['layer_ms_blocks']} old {rec['layer_ms_rowsplit']}")
    except Exception as exc:  # noqa: BLE001
        rec["timing_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log(f"C {C} start {start}: timing ERROR {rec['timing_error']}")
    return rec


def _selftest_verdict(out: Path) -> int:
    p = out / "selftest.json"
    if not p.exists():
        print("VERDICT selftest: no results")
        return 3
    recs = json.loads(p.read_text())
    ok = True
    for C, start in dict.fromkeys((r["C"], r["start"]) for r in recs):
        rs = [r for r in recs if (r["C"], r["start"]) == (C, start)]
        errs = [r for r in rs if "error" in r]
        if errs:
            ok = False
            print(f"RESULT 512x{C} start {start}: ERROR on rank(s) {[r['rank'] for r in errs]}: {errs[0]['error']}: FAIL")
            continue
        b = all(r["bitwise_new_old"] for r in rs)
        d = all(r["deterministic"] for r in rs)
        e = all(r["exact_own"] and r["finite"] and set(r["selected"]) == {512} for r in rs)
        yn = max(r["y_new_ref_rel_max"] for r in rs)
        yo = max(r["y_old_ref_rel_max"] for r in rs)
        good = b and d and e and yn <= Y_REF_LIMIT and yo <= Y_REF_LIMIT
        ok &= good
        print(f"RESULT 512x{C} start {start} ({len(rs)} ranks, {'segmented' if rs[0]['segmented'] else 'flat'}): "
              f"bitwise new==old {b} (rows differ max {max(r['rows_differ'] for r in rs)}, rel max "
              f"{max(r['new_old_rel_max'] for r in rs):.2e}), deterministic {d}, selection exact+512 {e}, y vs fp32 "
              f"rel max new {yn:.2e} old {yo:.2e}, scores rel max {max(r['scores_rel_max'] for r in rs):.2e}, layer "
              f"ms (rank 0) new {rs[0].get('layer_ms_blocks')} old {rs[0].get('layer_ms_rowsplit')}: "
              f"{'PASS' if good else 'FAIL'}")
    n = len(SELFTEST_CONTEXTS) * 2
    if len({(r['C'], r['start']) for r in recs}) < n:
        ok = False
        print(f"VERDICT selftest: incomplete ({len({(r['C'], r['start']) for r in recs})} of {n} cases)")
    print(f"VERDICT selftest: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 3


# ---------------------------------------------------------------------------------------------- rung 3: steps


def steps_worker(a) -> None:
    import torch.distributed as dist

    log = _init(a)
    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.service import settings as S
    from merlin.serving.glm5_flash.service import worker as W
    from merlin.serving.glm5_flash.service.scheduler import PrefillChunk

    flags = select_arm(a.arm)  # "old": the T 512 chunk on the strided row split (629d74a with the union on)
    ecfg = S.engine_config()
    assert ecfg.world == a.world, (ecfg.world, a.world)
    t0 = time.time()
    eng = W.build_engine(ecfg, a.rank, a.world, log)  # (the CPU stub with GLM_SERVICE_TEST_STUB=1: plumbing only)
    if hasattr(eng, "alloc_pools"):
        eng.alloc_pools()
    W._release(log, "engine build")
    orows = eng._own_rows(512, 1048576) if hasattr(eng, "_own_rows") else None
    log(f"arm {a.arm} {flags}: engine in {time.time() - t0:.0f} s; own rows at T 512 x 1M: "
        f"{None if orows is None else orows.cpu().tolist()[:3]}")
    shapes = step_shapes(a.arm, a.contexts)
    times = {s: [] for s in shapes}
    for rep in range(2 + a.reps):  # pass 0 (compile / load), pass 1 (the warm-up's), then reps more
        for X, C in shapes:
            st0 = C - X  # the bucket's deepest chunk (end C)
            ids = [(1000 + 7919 * i) % 150000 for i in range(X)]
            assert ecfg.prefill_shape([(st0, X)]) == (X, C), (ecfg.prefill_shape([(st0, X)]), X, C)
            if rep == 0:
                W._release_quiet()
            t1 = time.perf_counter()
            h = eng.prefill_launch([PrefillChunk(0, st0, ids) for _ in range(ecfg.dp)])
            if tuple(h.shape) != ("prefill", X, C):
                raise RuntimeError(f"launched {h.shape}, expected prefill {X}x{C}")
            eng.collect(h)
            dt = (time.perf_counter() - t1) * 1e3
            times[(X, C)].append(round(dt, 1))
            log(f"arm {a.arm}: prefill {X}x{C} pass {rep}: {dt:.1f} ms")
    res = {f"{X}x{C}": dict(pass0_ms=ts[0], pass1_ms=ts[1], median_ms=round(statistics.median(ts[1:]), 1),
                            passes_ms=ts[1:]) for (X, C), ts in times.items()}
    allr = [None] * a.world
    dist.all_gather_object(allr, res)
    if a.rank == 0:
        (Path(a.out) / f"steps_{a.arm}.json").write_text(json.dumps(dict(arm=a.arm, flags=flags, ranks=allr), indent=1))
    log("done")


def step_shapes(arm: str, contexts) -> list[tuple[int, int]]:
    """The (T, C) prefill steps an arm times, in the warm-up's order (deepest first): 512 x contexts, then (arms in
    STEP_ARMS_T2048) 2048 x STEP_T2048_CONTEXTS."""
    return [(512, C) for C in contexts] + ([(2048, C) for C in STEP_T2048_CONTEXTS] if arm in STEP_ARMS_T2048 else [])


def _steps_report(out: Path, arms: list[str], runs: dict, j7: dict) -> dict:
    rep = dict(arms={}, runs=runs, j7_flags_off_pass1_ms=j7)
    for arm in arms:
        p = out / f"steps_{arm}.json"
        if p.exists():
            rep["arms"][arm] = json.loads(p.read_text())
    lines = []
    for shape in dict.fromkeys(f"{X}x{C}" for arm in arms for X, C in step_shapes(arm, STEP_CONTEXTS)):
        row = [shape]
        for arm in arms:
            r = rep["arms"].get(arm, {}).get("ranks", [None])[0]
            row.append(f"{arm} pass1 {r[shape]['pass1_ms']} med {r[shape]['median_ms']}" if r and shape in r
                       else f"{arm} -")
        off = rep["arms"].get("off", {}).get("ranks", [None])[0]
        dev = (f" ({(off[shape]['pass1_ms'] / j7[shape] - 1) * 100:+.1f}%)" if off and shape in off and shape in j7
               else "")
        lines.append(" | ".join(row) + f" | j7 off {j7.get(shape)}{dev}")
    rep["table"] = lines
    (out / "steps.json").write_text(json.dumps(rep, indent=1))
    for ln in lines:
        print("RESULT", ln, flush=True)
    return rep


# -------------------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("selftest", "steps"))
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR") or ".")
    ap.add_argument("--contexts", type=int, nargs="+")
    ap.add_argument("--arms", nargs="+", default=["off", "old", "new"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=35000)
    ap.add_argument("--stall-s", type=float, default=1800.0)
    ap.add_argument("--timeout-s", type=float, default=3.5 * 3600)
    ap.add_argument("--comm-port", type=int, default=None, help="selftest's root comm port (default: the service's)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--arm", default="new", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.contexts = a.contexts or list(SELFTEST_CONTEXTS if a.mode == "selftest" else STEP_CONTEXTS)
    if a.worker:
        (selftest_worker if a.mode == "selftest" else steps_worker)(a)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    common = ["--out", str(out), "--contexts", *map(str, a.contexts), "--reps", str(a.reps), "--seed", str(a.seed)]
    print(f"[{time.time() - T0:8.1f}s] {a.mode}: head {os.popen(f'git -C {ROOT} rev-parse HEAD 2>/dev/null').read().strip()}"
          f" cores {os.environ.get('NEURON_RT_VISIBLE_CORES')} contexts {a.contexts}", flush=True)
    if a.mode == "selftest":
        run = spawn("selftest", 8, ["selftest", "--worker", *common], {}, out, a.comm_port or comm_ports(1)[0],
                    a.stall_s, a.timeout_s)
        code = _selftest_verdict(out)
        sys.exit(code if not (run["stopped"] or any(run["rc"])) else 4)
    from merlin.serving.glm5_flash.service import settings as S

    world = S.profile("AGENTX_UC_C32").world
    j7 = J7_PASS1_MS
    runs = {}
    ports = [a.comm_port] * len(a.arms) if a.comm_port else comm_ports(len(a.arms))
    for i, arm in enumerate(a.arms):  # one 32-rank engine per arm (its rank processes set the arm: `select_arm`)
        env = dict(GLM_PROFILE="AGENTX_UC_C32")
        runs[arm] = spawn(f"steps_{arm}", world, ["steps", "--worker", "--arm", arm, *common], env, out,
                          ports[i], a.stall_s, a.timeout_s)
        _steps_report(out, a.arms, runs, j7)
    sys.exit(0 if all(not r["stopped"] and not any(r["rc"]) for r in runs.values()) else 4)


if __name__ == "__main__":
    main()
