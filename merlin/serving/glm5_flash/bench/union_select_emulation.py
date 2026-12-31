"""glm-agentx-uc-c32 plan 15: the CPU emulation behind selftest.UNION_SERVED_ROW_FRAC (the served-only union check).

With Profile.union_debug off, dsa_union_t / dsa_union_seg check the served region's y against the CPU fp32 reference
over the REFERENCE's own top-512 selection (the served region exposes none), so a row whose device selection differs
from the reference's (a near-tie pool swap) may be off by more than TOL without any fault. This script measures how
often, at the self-test's own shapes, buckets and inputs (selftest.t512_union_case_inputs: every rank's arena stripe
assembled into the logical pooled keys and latents) on rank 0's DSA layer-3 shard (the checkpoint's; the indexer is
replicated): for each checked row (selftest.union_t_case_rows) the reference's index scores (union_ref_selection's
form) and an emulation of the device's bf16-input scores: the bf16 q_idx and head weights perturbed by a uniform
relative noise of +-eps (bf16 rounding paths that differ from the CPU's), eps calibrated so the emulated scores' rel
error matches the device's measured one (j55's debug runs, scores rel max 3.4e-3 .. 5.0e-3 on every rank). Per row:
does the exact top-512 (tie "lift") differ, and is y over the emulated selection off y over the reference's by more
than TOL (the same fp32 latents and weights: the selection's effect alone)?
-> F = max(5%, 3 x the fraction of rows whose selection differs), capped at 20% (the lead's rule); the y fraction is
the gate's own quantity (reported). The chunk's own pooled keys / latents are the pre-write case stripes (an
approximation: 512 of up to 262,144 pools).

    python -m merlin.serving.glm5_flash.bench.union_select_emulation [--model-dir /model] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--out", default="")
    ap.add_argument("--eps", default="0.002,0.004,0.008")
    ap.add_argument("--seed", type=int, default=15)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    from merlin.serving.glm5_flash.neuron.ops import dsa
    from merlin.serving.glm5_flash.reference.weights import Checkpoint
    from merlin.serving.glm5_flash.service import selftest as ST
    from merlin.serving.glm5_flash.service import settings as S

    torch.set_num_threads(4)
    cp, t0 = 8, time.time()
    w = dsa.shard_dsa(Checkpoint(a.model_dir), ST.LAYER, 0, cp)
    wo = w["o"]
    wo = dsa.dequant(wo.w, wo.s, torch.float32) if isinstance(wo, dsa.Fp8W) else wo.float()
    cases = {}
    for prof in ("AGENTX_UC_C32_COLO", "AGENTX_UC_C32_PD_P"):
        e = S.engine_config(prof=S.PROFILES[prof])
        cases.update({n: (T, C, 36000) for n, (T, C) in ST.union_t_cases(e, cp).items()})
        cases.update({n: (T, C, 37000) for n, (T, C) in ST.union_seg_cases(e, cp).items()})
    print(f"weights {time.time() - t0:.0f} s; cases {cases}", flush=True)
    gen = torch.Generator().manual_seed(a.seed)
    eps_list = [float(v) for v in a.eps.split(",")]
    res = {}
    for name, (T, C, seed) in cases.items():
        nv = T - ST.UNION_T_PAD
        ins = [ST.t512_union_case_inputs(C, cp, r, seed + C + T, n_valid=nv, T=T) for r in range(cp)]
        x, st = ins[0][0], int(ins[0][4][0])
        P, S_ = C // dsa.KPOOL, dsa.stripe(cp)
        pk = ST._stripes_logical([i[1]["pk"] for i in ins], dsa.PK_PAGE, cp)[S_ // dsa.KPOOL:S_ // dsa.KPOOL + P]
        pk = pk.float()
        lat = ST._stripes_logical([i[1]["lat"] for i in ins], dsa.ARENA_PAGE, cp)[S_:S_ + C].float()
        rows = [t for t in ST.union_t_case_rows(T, list(range(T // cp)))[0] if t < nv]

        def scores(q_idx, wts, nvis):
            s = torch.zeros(P)
            s[:nvis] = (F.relu(torch.matmul(q_idx, pk[:nvis].t()) * (dsa.IDX_DIM ** -0.5)) * wts[..., None]).sum(1)[0]
            return s

        def select(s, t):
            return dsa.select_pools(s.view(1, 1, P), torch.tensor([[st + t]], dtype=torch.int32), tie="lift")[0, 0]

        def y_over(sel, t, q):
            toks = dsa.token_mask(sel.view(1, 1, P), torch.tensor([[st + t]], dtype=torch.int32), C)[0, 0]
            lsel = lat[toks.nonzero().flatten()]
            q_lat = torch.einsum("hd,hdr->hr", q[0].float(), w["w_uk"].float()) * dsa.SCALE
            o = torch.einsum("hr,hvr->hv", torch.softmax(q_lat @ lsel.t(), -1) @ lsel, w["w_uv"].float())
            return F.linear(o.reshape(1, -1), wo)[0]

        out = {e: dict(sel_diff=0, y_off=0, scores_rel=[], y_rel=[]) for e in eps_list}
        for t in rows:
            q, _, q_idx, _, _, wts = dsa.project(x[0, t].view(1, -1), w)
            nvis = min((st + t + 1) // dsa.KPOOL, P)
            qf = q_idx.to(torch.bfloat16).float()
            s_ref = scores(qf, wts, nvis)
            m_ref = select(s_ref, t)
            y_ref = y_over(m_ref, t, q)
            for eps in eps_list:
                qe = qf * (1 + eps * (2 * torch.rand(qf.shape, generator=gen) - 1))
                we = wts * (1 + eps * (2 * torch.rand(wts.shape, generator=gen) - 1))
                s_e = scores(qe, we, nvis)
                m_e = select(s_e, t)
                o = out[eps]
                o["scores_rel"].append(ST._rel(s_e[:nvis], s_ref[:nvis]))
                if not torch.equal(m_e, m_ref):
                    o["sel_diff"] += 1
                    yr = ST._rel(y_over(m_e, t, q), y_ref)
                else:
                    yr = 0.0
                o["y_rel"].append(yr)
                o["y_off"] += not yr <= ST.TOL
        res[name] = {str(e): dict(rows=len(rows), sel_diff=o["sel_diff"], y_off=o["y_off"],
                                  sel_diff_frac=round(o["sel_diff"] / len(rows), 4),
                                  y_off_frac=round(o["y_off"] / len(rows), 4),
                                  scores_rel_median=round(statistics.median(o["scores_rel"]), 6),
                                  scores_rel_max=round(max(o["scores_rel"]), 6),
                                  y_rel_max=round(max(o["y_rel"]), 6),
                                  y_rel_rows=[round(v, 4) for v in o["y_rel"]]) for e, o in out.items()}
        print(name, json.dumps({e: {k: v for k, v in d.items() if k != "y_rel_rows"} for e, d in res[name].items()}),
              f"{time.time() - t0:.0f} s", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
