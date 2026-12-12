"""Which part of the gathered FP8 prefill region fails neuronx-cc (plan 15: [NCC_IRAC901] ResolveAccessConflict parent
mismatch, j103 / j106 / j109)? Each case below is its own compiled region on one LNC2 core with rank 0's real layer-1
FP8 experts, at the self-test's first failing shape (T = 128, uniform routing, seed as the self-test's T = 128 case):

  kernel        `moe_gathered_fp8` alone, every operand (mapping, scale tables) built on the host and copied in
  kernel_sum    the same plus the wrapper's view(2, T, H).sum(0)
  kernel_d<m>   the kernel alone with diagnostic switches m (moe_prefill_fp8_nki.DBG_*: 1 no zeroing, 2 no read of
                the partial rows, 4 no read or write of them, 8 x rows loaded directly, 16 one static trip; results
                wrong on purpose, only whether it compiles counts)
  mapping       the torch mapping alone (`gathered_fp8_inputs` minus the kernel): returns its operands
  lists         `token_lists` alone (find_nonzero_indices + the -1 -> T replace) on the host-built [T, E_L + 2] mask
  schedule      `gathered_mapping` with the token lists precomputed on the host
  n1            `gathered_rows` alone (tok, tokf, affl from the affinities and host-built lists: elementwise ops)
  n2            `gathered_blocks` alone (b2e, brow, n_iter from the affinities: plan 2 active_list ops)
  scales        `gathered_scales` alone
  routing       `local_routing` + `_dense_affinities_select(.., E_L + 2)` alone
  both          `routed_gathered_fp8` (mapping + kernel), the self-test's region
The pieces of the schedule graph that failed in j110 (ca74689's `gathered_mapping`, kept here verbatim):
  s1            the per-row weight lookup alone (transpose, flat index with clamp, index_select, * valid)
  s2            the block schedule alone (mask[:, :E_L] counts, ceil-div, cumsum, cum[-1], [NB, E_L] compares, where)
  s3            the n_iter arithmetic alone (0-d A on the host: (A + nprog - 1 - arange).clamp // nprog, (c + 1) // 2)

Per case: compiled or not (with the compiler's error tail), seconds, and a check of what it returned: the kernel cases
against the host fp32 reference (`routed_fp8_reference`), the mapping cases bit-exact against the host-built operands.
A failed compile does not stop the later cases. Safeguards: cwd in a fresh temp dir, a watchdog exits 3 when one case
makes no progress for --stall-s. Output probe_moe_gathered_compile.json (+ one PROBE line per case). Exit 1 when a
case named in --require failed to compile or its check failed (so a chained benchmark does not run), else 0.

    python -m merlin.serving.qwen3_8_flash_next.neuron.bench.probe_moe_gathered_compile --out $VIBESYS_ARTIFACTS_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
import time
import traceback
from pathlib import Path

import torch

from merlin.serving.qwen3_8_flash_next.neuron.bench.bench_moe_fp8 import Watchdog, load_moe


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "."))
    ap.add_argument("--model-dir", default=os.environ.get("QWEN_MODEL_DIR", "/model"))
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--cases", default="s1,s2,s3,n1,n2,schedule,mapping,kernel,both")
    ap.add_argument("--stall-s", type=float, default=1200.0)
    ap.add_argument("--require", default="", help="cases that must compile and pass their check (else exit 1)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(tempfile.mkdtemp(prefix="probe_gathered_"))  # neuronx-cc writes into its cwd: never the repo
    from merlin.serving.qwen3_8_flash_next.service.profiles import parse_cores

    os.environ["NEURON_RT_VISIBLE_CORES"] = str(parse_cores(os.environ.get("NEURON_RT_VISIBLE_CORES") or "0")[0])
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        os.environ["NEURON_RT_ROOT_COMM_ID"] = f"127.0.0.1:{sk.getsockname()[1]}"
    wd = Watchdog(a.stall_s, out)

    from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    res = {"env": rt.env_summary(), "T": a.T, "cases": []}
    path = out / "probe_moe_gathered_compile.json"
    wd.step("load weights")
    host = load_moe(a.model_dir, 1, 0)
    dev = rt.device(0)
    K = M._GATHERED_FP8[M._FP8_NPROG] if M._GATHERED_FP8 is not None else None
    cases, meta = build_cases(M, host, a.T, dev, K)
    res.update(meta)
    for name in [c for c in a.cases.split(",") if c]:
        fn, args, check = cases[name] if name in cases else kernel_variant(cases, K, int(name.split("_d")[1]))
        row = {"case": name}
        wd.step(f"case {name}")
        t0 = time.time()
        try:
            y = rt.compile(fn)(*args)
            rt.wait(y if isinstance(y, torch.Tensor) else y[0])
            row["compiled"] = True
            row["secs"] = round(time.time() - t0, 1)
            row.update(check(y))
        except Exception as e:  # noqa: BLE001 - record and go on to the next case
            row["compiled"] = "neuronx-cc" not in str(e) and "NCC_" not in str(e)
            row["secs"] = round(time.time() - t0, 1)
            row["error"] = f"{type(e).__name__}: {str(e)[-700:]}"
            traceback.print_exc()
        res["cases"].append(row)
        print("PROBE " + json.dumps(row), flush=True)
        path.write_text(json.dumps(res, indent=1))
    wd.step("done")
    res["failed_compiles"] = [r["case"] for r in res["cases"] if not r["compiled"]]
    path.write_text(json.dumps(res, indent=1))
    print("SUMMARY " + json.dumps({r["case"]: r.get("error", "ok")[:120] for r in res["cases"]}), flush=True)
    bad = [r["case"] for r in res["cases"] if r["case"] in a.require.split(",") and not _passed(r)]
    if bad:
        print(f"REQUIRED CASES FAILED: {bad}", flush=True)
        raise SystemExit(1)


def _passed(row: dict, tol: float = 2e-2) -> bool:
    """Compiled, and its check passed: every exact compare true, the fp32-reference error below tol."""
    if not row.get("compiled") or "error" in row:
        return False
    ex = row.get("exact")
    if ex is not None and not all(ex.values() if isinstance(ex, dict) else ex):
        return False
    return row.get("rel_vs_fp32_ref", 0.0) < tol


def build_cases(M, host: dict, T: int, dev, K):
    """{case: (fn, device args, check(result) -> dict)} and metadata, for rank weights `host` (see the docstring)."""
    EL, H = host["w_gu"].shape[0], host["w_gu"].shape[1]
    es = int(host["expert_start"])
    keys = ("w_gu", "w_gu_s", "w_down", "w_down_s")
    wh = {k: host[k] for k in keys}
    wdv = {k: host[k].to(dev) for k in keys}
    g = torch.Generator().manual_seed(102)  # the self-test's third case (T = 128 with its default rows)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    tw, tid = M.fp8_self_test_routing(T, EL, es, "uniform", seed=2)
    # host-built operands (the CPU path of the same functions: token_lists sorts on the host)
    wl, lid, _ = M.local_routing(tw, tid, es, EL)
    aff2 = M._dense_affinities_select(wl, lid, EL + 2)
    lists = M.token_lists(aff2 != 0)
    ins_h = M.gathered_fp8_inputs(x, tw, tid, wh, es)
    names = ("x", "w_gu", "w_gu_sp", "w_down", "w_down_sp", "tok", "tokf", "affl", "b2e", "brow", "n_iter")
    s_host = (_old_lookup(aff2, lists), _old_blocks(aff2), _old_n_iter(_old_A(aff2)))
    ref = M.routed_fp8_reference(x, tw, tid, wh, es)
    meta = {"T": T, "blocks": int((ins_h[9] < EL * (T // M.FP8_GATHER_ROWS)).sum()),
            "n_iter": ins_h[10].flatten().tolist()}

    def d(t):
        return t.to(dev)

    def rel(y):
        y = y.float()
        return float((y - ref).norm() / ref.norm().clamp_min(1e-30))

    def exact(got, want):
        got = got if isinstance(got, (tuple, list)) else (got,)
        want = want if isinstance(want, (tuple, list)) else (want,)
        return [bool(torch.equal(gg.cpu(), ww.cpu())) for gg, ww in zip(got, want)]

    def routing(tw_, tid_):
        wl_, lid_, _ = M.local_routing(tw_, tid_, es, EL)
        return M._dense_affinities_select(wl_, lid_, EL + 2)

    def mapping(x_, tw_, tid_, a, b, c, e):  # the operands it builds (not the weight views it passes through)
        r = M.gathered_fp8_inputs(x_, tw_, tid_, dict(w_gu=a, w_gu_s=b, w_down=c, w_down_s=e), es)
        return (r[2], r[4]) + tuple(r[5:])

    def both(x_, tw_, tid_, a, b, c, e):
        return M.routed_gathered_fp8(x_, tw_, tid_, dict(w_gu=a, w_gu_s=b, w_down=c, w_down_s=e), es)

    wargs = (wdv["w_gu"], wdv["w_gu_s"], wdv["w_down"], wdv["w_down_s"])
    kargs = tuple(d(t) for t in ins_h)
    cases = {
        "routing": (routing, (d(tw), d(tid)), lambda y: {"exact": exact(y, aff2)}),
        "scales": (M.gathered_scales, (wdv["w_gu_s"], wdv["w_down_s"]), lambda y: {"exact": exact(y, ins_h[2:5:2])}),
        "lists": (M.token_lists, (d(aff2 != 0),), lambda y: {"exact": exact(y, lists)}),
        "schedule": (lambda a2, idx: _schedule_given_lists(M, a2, idx), (d(aff2), d(lists)),
                     lambda y: {"exact": dict(zip(names[5:], exact(y, ins_h[5:])))}),
        "n1": (M.gathered_rows, (d(aff2), d(lists)), lambda y: {"exact": dict(zip(names[5:8], exact(y, ins_h[5:8])))}),
        "n2": (M.gathered_blocks, (d(aff2),), lambda y: {"exact": dict(zip(names[8:], exact(y, ins_h[8:])))}),
        "s1": (_old_lookup, (d(aff2), d(lists)), lambda y: {"exact": exact(y, s_host[0])}),
        "s2": (_old_blocks, (d(aff2),), lambda y: {"exact": exact(y, s_host[1])}),
        "s3": (_old_n_iter, (d(_old_A(aff2)),), lambda y: {"exact": exact(y, s_host[2])}),
        "mapping": (mapping, (d(x), d(tw), d(tid)) + wargs,
                    lambda y: {"exact": dict(zip(names[2:3] + names[4:],
                                                 exact(y, [ins_h[2], ins_h[4]] + list(ins_h[5:]))))}),
        "kernel": (lambda *args: K(*args), kargs, lambda y: {"rel_vs_fp32_ref": rel(y.cpu().view(2, T, H).sum(0))}),
        "kernel_sum": (lambda *args: K(*args).view(2, T, H).sum(0).to(torch.bfloat16), kargs,
                       lambda y: {"rel_vs_fp32_ref": rel(y.cpu())}),
        "both": (both, (d(x), d(tw), d(tid)) + wargs, lambda y: {"rel_vs_fp32_ref": rel(y.cpu())}),
    }
    return cases, meta


def kernel_variant(cases: dict, K, dbg: int):
    """The "kernel" case with diagnostic switches dbg (only whether it compiles counts)."""
    return (lambda *args: K(*args, dbg=dbg), cases["kernel"][1], lambda y: {"dbg": dbg})


def _old_lookup(aff2, idx, rows: int = 64):
    """s1: ca74689 `gathered_mapping`'s weight lookup (verbatim): affs [NR, rows] fp32."""
    T, EL2 = aff2.shape
    valid = idx < T
    flat = (torch.arange(EL2, device=aff2.device).view(EL2, 1) * T + idx.clamp(max=T - 1)).reshape(EL2 * T)
    affs = (aff2.t().contiguous().reshape(EL2 * T).index_select(0, flat) * valid.reshape(EL2 * T).float())
    return affs.reshape(EL2 * (T // rows), rows)


def _old_blocks(aff2, rows: int = 64, nprog: int = 2):
    """s2: ca74689 `gathered_mapping`'s block schedule (verbatim): (b2e, brow) [NB, 1] int32."""
    from merlin.serving.qwen3_8_flash_next.neuron.ops import moe as M

    T, EL2 = aff2.shape
    EL = EL2 - 2
    nper = T // rows
    dev = aff2.device
    mask = aff2 != 0
    bpe = (mask[:, :EL].sum(0) + rows - 1) // rows  # [EL]
    cum = torch.cumsum(bpe, 0)
    A = cum[-1]
    NB = min(M._worst_case_blocks(T, EL, rows), EL * nper) + 2 * nprog
    b = torch.arange(NB, device=dev)
    le = cum.view(1, EL) <= b.view(NB, 1)  # [NB, EL]
    e = le.sum(1)
    j = b - (bpe.view(1, EL) * le).sum(1)
    act = b < A
    brow = torch.where(act, e * nper + j, EL * nper)
    b2e = torch.where(act, e, 0)
    return b2e.to(torch.int32).view(NB, 1), brow.to(torch.int32).view(NB, 1)


def _old_A(aff2, rows: int = 64):
    """The block count A as a 0-d int64 (host), the input of s3."""
    return ((aff2[:, :-2] != 0).sum(0).add(rows - 1).div(rows, rounding_mode="floor")).sum()


def _old_n_iter(A, nprog: int = 2):
    """s3: ca74689 `gathered_mapping`'s n_iter arithmetic (verbatim) from a 0-d A: [nprog, 1] int32."""
    c = (A + nprog - 1 - torch.arange(nprog, device=A.device)).clamp(min=0) // nprog
    n_iter = (c + 1) // 2
    return n_iter.to(torch.int32).view(nprog, 1)


def _schedule_given_lists(M, aff2, idx):
    """`gathered_mapping` with `token_lists` replaced by precomputed lists idx (the rest of its torch ops)."""
    real = M.token_lists
    M.token_lists = lambda mask: idx
    try:
        return M.gathered_mapping(aff2)
    finally:
        M.token_lists = real


if __name__ == "__main__":
    main()
