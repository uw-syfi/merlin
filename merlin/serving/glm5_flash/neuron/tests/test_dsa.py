"""DSA op family on device vs the CPU fp32 reference (`GLMReference.dsa_block`), real weights, TP shards.

Run (cores 16-23 only):
  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=16 -- python -m pytest glmflash/neuron/tests/test_dsa.py -q -s
  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=16 -- python -m merlin.serving.glm5_flash.neuron.tests.test_dsa [--layer 3] [--tp 8]

One synthetic sequence (bf16 hidden states, RMS-normalised like the input_layernorm output) drives both sides.
For every TP rank (sequentially on one core) a fresh cache set runs the step sequence below; partial outputs
are summed on CPU in fp32 and compared with the fp32 reference. The caches written on device are reused by the
later steps (A -> B -> C -> E); decode D uses slots host-filled with the reference's (bf16-rounded) entries.

  A  prefill T=2048, start=0,    C=2048 (dense regime: every row sees <= 512 pools)
  B  prefill T=2048, start=2048, C=4096 (sparse: rows past position 2051 select the top-512 of up to 1024 pools)
  C  prefill T=64,   start=4096, C=8192, n_valid=50 (padding rows -> scratch slot 0)
  D  decode  B=4, positions 2052/2999/3500/4095, C=4096 (host-filled slots 1, 2, 4, 5)
  E  decode  B=1, position 4146 (continues C's slot), C=8192

Metrics per step: output rel err (TP-summed) vs the independent fp32 chain (`y_rel_err`, includes near-tie
selection flips; tolerance 5e-2) and vs the fp32 chain run on the device's own selection (`y_rel_err_dev_sel`,
the attention numerics; tolerance 2e-2), selection agreement (fraction of rows whose selected pool set
equals the reference's), mean pool-set overlap, selection exactness on identical scores (device scores fed
to `ops.indexer_select`: must be 1.0), cache rel err of the written rows, scratch-only padding writes.
Results are appended to logs/dsa/test_results.jsonl.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time

import pytest
import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.neuron.ops import common, dsa
from merlin.serving.glm5_flash.reference import ops as R
from merlin.serving.glm5_flash.reference.model import GLMReference

RESULTS = os.environ.get("DSA_RESULTS", "logs/dsa/test_results.jsonl")
REF_CACHE = os.environ.get("DSA_REF_CACHE", "/scratch/tmp/dsa_ref")
TOL = 2e-2
TOL_E2E = 5e-2
SEQ = 4160
CMAX = 8192
S = 8
MAIN_SLOT = 3
DEC_POS = (2052, 2999, 3500, 4095)
DEC_SLOTS = (1, 2, 4, 5)


def _log(rec):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def make_x(n, layer, ck, seed=0):
    """Synthetic attention input: (Gaussian + slowly varying shared component), RMS-normalised, x input_layernorm."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, dsa.HIDDEN, generator=g)
    slow = torch.randn(n // 64 + 2, dsa.HIDDEN, generator=g)
    idx = torch.arange(n) / 64.0
    lo = idx.floor().long()
    fr = (idx - lo)[:, None]
    shared = slow[lo] * (1 - fr) + slow[lo + 1] * fr
    h = base + 1.5 * shared
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
    w = ck.get(f"layers.{layer}.input_layernorm.weight")
    return (h * w).to(torch.bfloat16)


# ----------------------------------------------------------------------------- reference side
class Ref:
    """fp32 reference driven over the sequence; keeps state, selection traces and indexer scores per step."""

    def __init__(self, layer, ref: GLMReference):
        self.m, self.layer = ref, layer
        self.c = ref.cfg

    def proj(self, x):
        """Per-token cache entries (latent, idx_k, idx_gate) of the reference, fp32."""
        p = f"layers.{self.layer}.self_attn."
        ip = p + "indexer."
        w = self.m.w
        lat = R.rms_norm(F.linear(x, w(p + "kv_a_proj_with_mqa.weight")), w(p + "kv_a_layernorm.weight"),
                         self.c.rms_norm_eps)
        ik = R.layer_norm(F.linear(x, w(ip + "wk.weight")), w(ip + "k_norm.weight"), w(ip + "k_norm.bias"))
        ig = F.linear(x, w(ip + "index_kpool_compress_gate"))
        return lat, ik, ig

    def scores(self, x, ls):
        """Reference indexer scores [T, n_pools] for rows x given the state AFTER the step (ls includes x)."""
        p = f"layers.{self.layer}.self_attn."
        ip = p + "indexer."
        w = self.m.w
        c = self.c
        q_resid = R.rms_norm(F.linear(x, w(p + "q_a_proj.weight")), w(p + "q_a_layernorm.weight"), c.rms_norm_eps)
        iq = F.linear(q_resid, w(ip + "wq_b.weight")).view(x.shape[0], c.idx_heads, c.idx_head_dim)
        pool_k = R.indexer_pool_keys(ls.idx_k, ls.idx_gate, w(ip + "index_kpool_compress_ape"))
        wts = F.linear(x, w(ip + "weights_proj.weight")).float() * c.idx_heads ** -0.5
        return R.indexer_scores(iq, wts, pool_k, c.idx_head_dim ** -0.5)

    def out_with_sel(self, x, latent, sel):
        """The reference attention output (fp32 chain) of rows x over GIVEN token selections `sel` (list of index
        tensors), with `latent` covering every selected token: isolates the attention numerics from selection
        flips."""
        p = f"layers.{self.layer}.self_attn."
        w, c = self.m.w, self.c
        q_resid = R.rms_norm(F.linear(x, w(p + "q_a_proj.weight")), w(p + "q_a_layernorm.weight"), c.rms_norm_eps)
        q = F.linear(q_resid, w(p + "q_b_proj.weight")).view(x.shape[0], c.num_heads, c.qk_head_dim)
        o = R.sparse_mla_attention(q, latent, w(p + "kv_b_proj.weight"), sel, num_heads=c.num_heads,
                                   qk_dim=c.qk_head_dim, v_dim=c.v_head_dim, scale=c.qk_head_dim ** -0.5)
        return F.linear(o, w(p + "o_proj.weight"))

    def step(self, x, ls, start):
        tr = {}
        pos = torch.arange(start, start + x.shape[0])
        y = self.m.dsa_block(self.layer, x, ls, pos, trace=tr)
        sel = tr[f"layers.{self.layer}.dsa.sel"]
        return y, sel, self.scores(x, ls)


def ref_pool_sets(sel, positions):
    """Reference token lists -> pool-id sets (complete pools only; the tail is implied by the position)."""
    out = []
    for toks, p in zip(sel, positions):
        full = 4 * ((p + 1) // 4)
        out.append(set((toks[toks < full] // 4).tolist()))
    return out


def dev_pool_sets(poolsel):
    return [set(torch.nonzero(r).flatten().tolist()) for r in poolsel]


def sel_stats(dev_sets, ref_sets):
    eq = sum(a == b for a, b in zip(dev_sets, ref_sets)) / len(ref_sets)
    ov = [len(a & b) / len(b) if b else float(a == b) for a, b in zip(dev_sets, ref_sets)]
    return eq, sum(ov) / len(ov), min(ov)


# ----------------------------------------------------------------------------- device side
class Steps:
    def __init__(self, dev, select="radix", attn="dense"):
        self.dev = dev
        self.fns = {}
        self.select, self.attn = select, attn

    def fn(self, C):
        if C not in self.fns:
            f = functools.partial(dsa.dsa_forward, C=C, select=self.select, attn=self.attn, debug=True)
            self.fns[C] = f if self.dev.type == "cpu" else _compile(f)
        return self.fns[C]

    def run(self, x, w, cache, slots, start, n_valid, C):
        d = self.dev
        it = lambda v: torch.tensor(v, dtype=torch.int32).to(d)  # noqa: E731
        out = self.fn(C)(x.to(d), w, cache["lat"], cache["ik"], cache["ig"], it(slots), it(start), it(n_valid))
        return {k: v.cpu() for k, v in out.items()}


def _compile(f):
    from merlin.serving.glm5_flash.neuron import runtime as rt

    return rt.compile(f)


def run_suite(layer=3, tp=8, dev=None, ranks=None, select="radix", steps=("A", "B", "C", "D", "E"), attn="dense"):
    torch.manual_seed(0)
    if dev is None:
        from merlin.serving.glm5_flash.neuron import runtime as rt

        dev = rt.device(0)
    ref_m = GLMReference(layers=[layer])
    ck = ref_m.ck
    x = make_x(SEQ, layer, ck, seed=layer)
    xf = x.float()
    R_ = Ref(layer, ref_m)

    # ---- reference (cached on disk: ~3-7 min of CPU per layer)
    cpath = os.path.join(REF_CACHE, f"dsa_ref_L{layer}_seq{SEQ}.pt")
    if os.path.exists(cpath):
        blob = torch.load(cpath)
        ref, lat_all, ik_all, ig_all = blob["ref"], blob["lat_all"], blob["ik_all"], blob["ig_all"]
        ls = ref_m.new_state().layers[layer]
        ls.latent, ls.idx_k, ls.idx_gate = blob["final"]
        print(f"reference loaded from {cpath}", flush=True)
    else:
        t0 = time.time()
        ls = ref_m.new_state().layers[layer]
        ref = {}
        ref["A"] = R_.step(xf[:2048], ls, 0)
        ref["B"] = R_.step(xf[2048:4096], ls, 2048)
        ref["C"] = R_.step(xf[4096:4146], ls, 4096)
        lat_all, ik_all, ig_all = ls.latent.clone(), ls.idx_k.clone(), ls.idx_gate.clone()  # 4146 tokens
        dec = []
        for p in DEC_POS:
            l2 = ref_m.new_state().layers[layer]
            l2.latent, l2.idx_k, l2.idx_gate = lat_all[:p].clone(), ik_all[:p].clone(), ig_all[:p].clone()
            dec.append(R_.step(xf[p:p + 1], l2, p))
        ref["D"] = (torch.cat([d[0] for d in dec]), [d[1][0] for d in dec], [d[2] for d in dec])
        ref["E"] = R_.step(xf[4146:4147], ls, 4146)
        print(f"reference done in {time.time() - t0:.0f}s", flush=True)
        os.makedirs(REF_CACHE, exist_ok=True)
        torch.save({"ref": ref, "lat_all": lat_all, "ik_all": ik_all, "ig_all": ig_all,
                    "final": (ls.latent, ls.idx_k, ls.idx_gate)}, cpath + ".tmp")
        os.replace(cpath + ".tmp", cpath)

    plan = {
        "A": dict(rows=x[None, :2048], slots=[MAIN_SLOT], start=[0], n_valid=[2048], C=2048, pos=list(range(2048))),
        "B": dict(rows=x[None, 2048:4096], slots=[MAIN_SLOT], start=[2048], n_valid=[2048], C=4096,
                  pos=list(range(2048, 4096))),
        "C": dict(rows=x[None, 4096:4160], slots=[MAIN_SLOT], start=[4096], n_valid=[50], C=8192,
                  pos=list(range(4096, 4146))),
        "D": dict(rows=torch.stack([x[p:p + 1] for p in DEC_POS]), slots=list(DEC_SLOTS), start=list(DEC_POS),
                  n_valid=[1] * 4, C=4096, pos=list(DEC_POS)),
        "E": dict(rows=x[None, 4146:4147], slots=[MAIN_SLOT], start=[4146], n_valid=[1], C=8192, pos=[4146]),
    }
    st = Steps(dev, select, attn)
    ranks = list(range(tp)) if ranks is None else ranks
    ysum = {k: None for k in steps}
    dbg0, cache_err, scratch_ok = {}, {}, {}
    timing = {}
    for r in ranks:
        w = common.to_device(dsa.shard_dsa(ck, layer, r, tp), dev)
        cache = dsa.new_cache(S, CMAX)
        for s, p in zip(DEC_SLOTS, DEC_POS):  # host-fill decode slots with the reference entries (bf16)
            cache["lat"][s, :p] = lat_all[:p].to(torch.bfloat16)
            cache["ik"][s, :p] = ik_all[:p].to(torch.bfloat16)
            cache["ig"][s, :p] = ig_all[:p].to(torch.bfloat16)
        cache = {k: v.to(dev) for k, v in cache.items()}
        for k in steps:
            pl = plan[k]
            t0 = time.time()
            out = st.run(pl["rows"], w, cache, pl["slots"], pl["start"], pl["n_valid"], pl["C"])
            timing.setdefault(k, []).append(round(time.time() - t0, 1))
            y = out["y"].float()
            if k == "D":
                y = y[:, 0]
            else:
                y = y[0, : pl["n_valid"][0]]
            ysum[k] = y if ysum[k] is None else ysum[k] + y
            if r == ranks[0]:
                dbg0[k] = out
        if r == ranks[0]:
            c = {kk: v.cpu() for kk, v in cache.items()}
            n = ls.latent.shape[0] if "E" in steps else 4146
            cache_err = {kk: common.rel_err(c[kk][MAIN_SLOT, :n], ref_all[:n]) for kk, ref_all in
                         (("lat", ls.latent), ("ik", ls.idx_k), ("ig", ls.idx_gate))}
            scratch_ok = {
                "padding_rows_untouched": bool((c["lat"][MAIN_SLOT, n:].abs().sum() == 0).item()),
                "other_slots_untouched": bool(all((c["lat"][s].abs().sum() == 0).item() for s in (6, 7))),
                "decode_rows_rel_err": common.rel_err(
                    torch.stack([c["lat"][s, p] for s, p in zip(DEC_SLOTS, DEC_POS)]), lat_all[list(DEC_POS)]),
            }
        print(f"rank {r} done", {k: timing[k][-1] for k in steps}, flush=True)

    res = []
    for k in steps:
        pl = plan[k]
        y_ref, sel_ref, sc_ref = ref[k]
        o = dbg0[k]
        if k == "D":
            dev_sets, sc_rows, ps_rows = [], [], []
            for b in range(4):
                P = (DEC_POS[b] + 1) // 4
                dev_sets += dev_pool_sets(o["poolsel"][b, :, :P])
                sc_rows.append((o["scores"][b, 0, :P], sc_ref[b][0, :P], DEC_POS[b]))
            ref_sets = ref_pool_sets(sel_ref, pl["pos"])
        else:
            n = pl["n_valid"][0]
            ref_sets = ref_pool_sets(sel_ref, pl["pos"])
            dev_sets = dev_pool_sets(o["poolsel"][0, :n])
            P = sc_ref.shape[1]
            sc_rows = [(o["scores"][0, t, :P], sc_ref[t, :P], pl["pos"][t]) for t in range(n)]
        eq, ov, ov_min = sel_stats(dev_sets, ref_sets)
        # exactness of the device selection given its own scores
        same = 0
        for (sd, _, p), ds in zip(sc_rows, dev_sets):
            r_sel = R.indexer_select(sd[None].float(), torch.tensor([p]), topk_pools=512, kpool=4, tail=False)[0]
            same += set((r_sel // 4)[::4].tolist()) == ds
        sc_err = common.rel_err(torch.cat([a for a, _, _ in sc_rows]), torch.cat([b for _, b, _ in sc_rows]))
        sparse_rows = sum(1 for p in pl["pos"] if (p + 1) // 4 > 512)
        # reference output over the DEVICE's selection (attention numerics without selection flips)
        dev_tok = [torch.tensor(sorted(4 * j + i for j in ds for i in range(4)) + list(range(4 * ((p + 1) // 4), p + 1)),
                                dtype=torch.long) for ds, p in zip(dev_sets, pl["pos"])]
        x_rows = xf[list(pl["pos"])]
        y_same = R_.out_with_sel(x_rows, ls.latent, dev_tok)
        rec = dict(test="dsa", layer=layer, tp=tp, ranks=len(ranks), select=select, attn=attn, step=k,
                   B=len(pl["slots"]), T=pl["rows"].shape[1], C=pl["C"], rows=len(pl["pos"]), sparse_rows=sparse_rows,
                   y_rel_err=common.rel_err(ysum[k], y_ref), y_rel_err_dev_sel=common.rel_err(ysum[k], y_same),
                   scores_rel_err=sc_err, sel_rows_equal=eq,
                   sel_overlap_mean=ov, sel_overlap_min=ov_min, sel_exact_same_scores=same / len(sc_rows),
                   wall_s_first_rank=timing[k][0])
        res.append(rec)
        _log(rec)
    _log(dict(test="dsa_cache", layer=layer, tp=tp, select=select, attn=attn, cache_rel_err=cache_err, **scratch_ok))
    return res, cache_err, scratch_ok


# ----------------------------------------------------------------------------- pytest
@pytest.mark.parametrize("layer", [3, 43])
def test_dsa_tp8(layer):
    res, cache_err, scr = run_suite(layer=layer, tp=8)
    for r in res:
        assert r["y_rel_err_dev_sel"] < TOL, r  # attention numerics on identical selections
        assert r["y_rel_err"] < TOL_E2E, r  # vs the independent fp32 chain (includes near-tie selection flips)
        assert r["sel_exact_same_scores"] == 1.0, r
    assert max(cache_err.values()) < 1e-2, cache_err
    assert scr["padding_rows_untouched"] and scr["other_slots_untouched"], scr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--ranks", type=str, default=None, help="comma list (default all)")
    ap.add_argument("--select", default="radix")
    ap.add_argument("--steps", default="ABCDE")
    ap.add_argument("--attn", default="dense")
    ap.add_argument("--cpu", action="store_true", help="run the op on CPU (validates the math, not the device)")
    a = ap.parse_args()
    ranks = None if a.ranks is None else [int(v) for v in a.ranks.split(",")]
    run_suite(layer=a.layer, tp=a.tp, dev=torch.device("cpu") if a.cpu else None, ranks=ranks, select=a.select,
              steps=tuple(a.steps), attn=a.attn)
