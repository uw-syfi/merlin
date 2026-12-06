"""Device tests: mHC pre/post and the embedding / LM head shards vs the CPU reference (real weights).

scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=2 -- python -m merlin.serving.glm5_flash.neuron.tests.test_mhc_head
"""

from __future__ import annotations

import json
import sys

import torch

from merlin.serving.glm5_flash.neuron import runtime as rt
from merlin.serving.glm5_flash.neuron.ops import mhc
from merlin.serving.glm5_flash.neuron.ops.common import rel_err, to_device
from merlin.serving.glm5_flash.reference import ops as R
from merlin.serving.glm5_flash.reference.config import TextConfig
from merlin.serving.glm5_flash.reference.weights import Checkpoint


def main():
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    torch.manual_seed(0)
    res = {}
    # realistic streams: run the reference's layer 0 on embeddings to get non-identical streams
    for N in (8, 512, 4096):
        ids = torch.randint(0, cfg.vocab_size, (N,))
        x = torch.nn.functional.embedding(ids, ck.get("embed_tokens.weight"))
        s = x.unsqueeze(1).expand(-1, 4, -1) * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1)
        s = s + 0.01 * torch.randn_like(s)
        w = mhc.shard_hc(ck, 5)
        ref_pre, ref_post, ref_comb = R.hc_weights(s, ck.get("layers.5.hc_attn_fn"), w["attn"]["base"], w["attn"]["scale"],
                                                   eps_norm=cfg.rms_norm_eps, hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
        ref_col = R.hc_collapse(s, ref_pre)
        y = torch.randn(N, 4096) * 0.3
        ref_new = R.hc_expand(y, s, ref_post, ref_comb)
        wd = to_device(w["attn"], d)
        sb = s.to(torch.bfloat16)
        for mix in ("fp32", "bf16"):
            f = rt.compile(lambda st, ww, mix=mix: mhc.hc_pre(st, ww, mix_dtype=mix))
            col, post, comb = f(sb.to(d), wd)
            g = rt.compile(mhc.hc_post)
            new = g(y.to(torch.bfloat16).to(d), sb.to(d), post, comb)
            r = {"collapsed": rel_err(col, ref_col), "post": rel_err(post, ref_post), "comb": rel_err(comb, ref_comb),
                 "streams": rel_err(new, ref_new)}
            res[f"hc N={N} mix={mix}"] = r
            print(f"hc N={N} mix={mix}", json.dumps({k: f"{v:.2e}" for k, v in r.items()}), flush=True)
            if N == 4096:
                print("   device", rt.device_bench(f, sb.to(d), wd, iters=10, warm=2)["total_median_ms"], "ms (pre)",
                      rt.device_bench(g, y.to(torch.bfloat16).to(d), sb.to(d), post, comb, iters=10, warm=2)["total_median_ms"], "ms (post)")
    # head: tp 8 shards, combine on CPU
    tp = 8
    N = 16
    ids = torch.randint(0, cfg.vocab_size, (N,))
    streams = torch.randn(N, 4, 4096) * 0.5
    h_ref = R.rms_norm(streams.mean(1), ck.get("norm.weight"), cfg.rms_norm_eps)
    logits_ref = h_ref @ ck.get("lm_head.weight").t()
    emb_ref = torch.nn.functional.embedding(ids, ck.get("embed_tokens.weight"))
    emb, vals, gids = 0, [], []
    for r in range(tp):
        w = to_device(mhc.shard_head(ck, r, tp, cfg.vocab_size), d)
        e = rt.compile(mhc.embed_partial)(ids.to(torch.int32).to(d), w)
        emb = emb + e.cpu().float()
        h = rt.compile(mhc.final_hidden)(streams.to(torch.bfloat16).to(d), w)
        lg = rt.compile(mhc.lm_head_logits)(h, w)
        v, i = rt.compile(mhc.local_argmax)(lg, w)
        vals.append(v.cpu())
        gids.append(i.cpu())
    greedy = mhc.combine_argmax(torch.stack(vals), torch.stack(gids))
    agree = (greedy == logits_ref.argmax(-1)).float().mean().item()
    print("embed rel err", f"{rel_err(emb, emb_ref):.2e}", "greedy agreement", agree)
    res["embed"] = rel_err(emb, emb_ref)
    res["greedy_agree"] = agree
    ok = all(v["streams"] < 2e-2 and v["collapsed"] < 2e-2 for k, v in res.items() if k.startswith("hc")) and res["embed"] < 1e-2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
