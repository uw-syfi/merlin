"""CPU, NKI simulator: is the prototype site with the q_lat chain inside (bench/dsa_qlat_nki.py) numerically the served one?
8 simulated ranks, every in-kernel all-gather for real, layer 3's checkpoint weights (MODEL_DIR). Result at 8 rows, 262,144
tokens: (a) holds; (b) 2.04e-3 relative for both, 76 of 262,144 values differ between them.

(a) level 4's site (`cp_site_cc_r2_tkg`) fed the prototype's own gathered q_lat: sel, cand, keep, stats, scores and o_lat bit
    for bit on every rank; the gathered q_lat identical on all ranks;
(b) that q_lat against fp64 (rounding-free sums), beside the served torch expressions (bf16 results) against the same.

    python -m merlin.serving.glm5_flash.bench.dsa_qlat_sim MODEL_DIR B C [kind]
"""

import os
import sys

os.environ["NKI_SIMULATOR"] = "1"
os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"


def main(model: str, B: int, C: int, kind: str = "base") -> bool:
    import nki
    import torch
    from nki._simulator import simulate_kernel_multi_rank

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.neuron.ops import dsa_cp_site_r2_nki as SR
    from merlin.serving.glm5_flash.bench import dsa_qlat_nki as SQ
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.neuron.tests import test_dsa_cp_site as T

    cp = T.CP
    Pl = dsa.cp_local_pages(C, cp) * dsa.PK_PAGE
    ins = [T.case_inputs(C, B, kind, rank=r)[:7] for r in range(cp)]
    ck = Checkpoint(model)
    W = [dsa.shard_dsa(ck, 3, r, cp) for r in range(cp)]
    g = torch.Generator().manual_seed(5)
    x2 = torch.randn(B, dsa.HIDDEN, generator=g).to(torch.bfloat16)
    qr = dsa._rms(dsa.lin(x2, W[0]["q_a"]), W[0]["q_a_norm"])
    npy = lambda t: t.numpy() if t.dtype != torch.bfloat16 else t.contiguous().view(torch.uint16).numpy().view(T._bf16_np())  # noqa: E731
    head = lambda x: tuple(npy(t) for t in (x[1].to(torch.bfloat16), x[2], x[4].view(-1, 4096), x[5], x[6]))  # noqa: E731
    lat = lambda x: npy(x[3].view(x[3].shape[0] // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA))  # noqa: E731
    kw = dict(cp=cp, n=T.N, Pl=Pl, world=cp, debug=1)
    run = lambda fn, a: [[T._t(v) for v in r] for r in simulate_kernel_multi_rank(nki.jit(fn), a, [kw] * cp, cp, lnc=2)]  # noqa: E731
    new = run(SQ.cp_site_cc_r2q_tkg, [head(ins[r]) + (npy(qr), npy(W[r]["q_b"].t()), npy(W[r]["w_uk"]), lat(ins[r]))
                                      for r in range(cp)])
    fix = lambda t: t if t.dtype == torch.bfloat16 else t.view(torch.bfloat16)  # noqa: E731
    qa = [fix(o[6]).view(B, 64, 512) for o in new]
    ok = all(T.bits_equal(qa[0], q) for q in qa)
    print("q_lat identical on all ranks:", ok, flush=True)
    old = run(SR.cp_site_cc_r2_tkg, [head(ins[r]) + (npy(qa[0]), lat(ins[r])) for r in range(cp)])
    names = ("o_lat", "stats", "sel", "keep", "cand", "scores")
    for r in range(cp):
        eq = {nm: bool((new[r][i].contiguous().view(torch.uint8) == old[r][i].contiguous().view(torch.uint8)).all())
              for i, nm in enumerate(names)}
        ok &= all(eq.values())
        print("rank", r, eq, "kept", int((new[r][3] > 0).sum()), flush=True)
    served, exact = [], []
    for w in W:
        q = dsa.lin(qr, w["q_b"]).view(B, -1, dsa.QK_DIM)
        served.append(torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE)
        q = (qr.double() @ w["q_b"].double().t()).view(B, -1, dsa.QK_DIM)
        exact.append(torch.einsum("bhd,hdr->bhr", q, w["w_uk"].double()) * dsa.SCALE)
    served, exact = torch.cat(served, 1), torch.cat(exact, 1)
    for nm, v in (("prototype", qa[0]), ("served torch ops", served)):
        d = v.double() - exact
        print(f"q_lat {nm} vs fp64: rel (norm) {float(d.norm() / exact.norm()):.3e} max abs / rms "
              f"{float(d.abs().max() / exact.pow(2).mean().sqrt()):.3e}", flush=True)
    print("elements bit-equal prototype / served torch ops:", int((qa[0] == served).sum()), "of", served.numel())
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:5]) else 1)
