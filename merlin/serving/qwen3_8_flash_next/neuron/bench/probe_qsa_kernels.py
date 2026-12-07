"""Probe: can nkilib attention kernels take QSA shapes (head dim 256, GQA 12:1)?

Run: scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m flashnext.neuron.bench.probe_qsa_kernels [which]
"""

from __future__ import annotations

import math
import sys
import traceback

import torch

from merlin.serving.qwen3_8_flash_next.neuron import runtime as rt


def ref_attn(q, k, v, mask):
    """q [Hq, Tq, D], k/v [Hkv, S, D], mask [Tq, S] bool (shared by heads)."""
    rep = q.shape[0] // k.shape[0]
    k = k.float().repeat_interleave(rep, 0)
    v = v.float().repeat_interleave(rep, 0)
    s = torch.einsum("htd,hsd->hts", q.float(), k) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("hts,hsd->htd", torch.softmax(s, -1), v)


def probe_cte(T=256, P=512, used=300):
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa import _cte_prefix_attention

    dev = rt.device(0)
    torch.manual_seed(0)
    q = torch.randn(24, T, 256, dtype=torch.bfloat16)
    k = torch.randn(2, T, 256, dtype=torch.bfloat16)
    v = torch.randn(2, T, 256, dtype=torch.bfloat16)
    kp = torch.randn(2, P, 256, dtype=torch.bfloat16)
    vp = torch.randn(2, P, 256, dtype=torch.bfloat16)
    fn = rt.compile(_cte_prefix_attention)
    out = fn(q.to(dev), k.to(dev), v.to(dev), kp.to(dev), vp.to(dev), torch.tensor([used], dtype=torch.int32).to(dev))
    rt.wait(out)
    K = torch.cat([kp[:, :used], k], 1)
    V = torch.cat([vp[:, :used], v], 1)
    mask = torch.arange(used + T)[None, :] <= (torch.arange(T)[:, None] + used)
    r = ref_attn(q, K, V, mask)
    print(f"cte T={T} P={P} used={used}: rel_err={rt.rel_err(out.cpu(), r):.3e}", flush=True)


def probe_tkg(B=4, S=2304):
    from merlin.serving.qwen3_8_flash_next.neuron.ops.qsa import _tkg_gathered_attention

    dev = rt.device(0)
    torch.manual_seed(0)
    H = 12
    q = torch.randn(B, H, 256, dtype=torch.bfloat16)  # B = requests*kv heads (folded)
    kp = torch.randn(B, S, 256, dtype=torch.bfloat16)
    vp = torch.randn(B, S, 256, dtype=torch.bfloat16)
    valid = torch.rand(B, S) < 0.9
    valid[:, -1] = False
    fn = rt.compile(_tkg_gathered_attention)
    out = fn(q.to(dev), kp.to(dev), vp.to(dev), valid.to(dev))
    rt.wait(out)
    errs = []
    for b in range(B):
        r = ref_attn(q[b][:, None], kp[b][None], vp[b][None], valid[b][None])[:, 0]
        errs.append(rt.rel_err(out.cpu()[b], r))
    print(f"tkg B={B} S={S}: rel_err max={max(errs):.3e}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["tkg", "cte"]
    for w in which:
        try:
            {"cte": probe_cte, "tkg": probe_tkg}[w]()
        except Exception:
            print(f"PROBE {w} FAILED", flush=True)
            traceback.print_exc()
