"""Device tests of the KDA op family (glmflash/neuron/ops/kda.py) against `GLMReference.kda_block` (fp32 CPU).

Real weights of one KDA layer; every TP rank's shard runs sequentially on ONE logical core, partial outputs are
summed on CPU (the all-reduce), rank states are concatenated by head and compared with the reference state.

Run (one logical core; results appended to logs/kda/test_results.jsonl):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m merlin.serving.glm5_flash.neuron.tests.test_kda --layers 0 4 --tp 8

Cases per (layer, tp):
  seqA  fresh: prefill 64 -> prefill 2048 (non-zero state) -> prefill 200 in a 256 bucket -> prefill 2 valid rows in
        a 64 bucket (conv state mixes old state and new rows) -> 4 decode steps (B=1)
  seqB  fresh: prefill 200 in a 256 bucket;  seqC fresh: prefill 1500 in a 2048 bucket (at tp=4 the padding
        starts inside the second 1024-row token block);  seqD fresh: prefill 64
  batch decode B=3 over (seqB, seqD, seqA) states, each row checked against its own reference sequence
  padding: bucket 256 with n_valid=200, padding rows random vs zero -> states and valid outputs bitwise equal;
           n_valid=0 -> conv and ssm bitwise unchanged
  conv semantics: after every prefill the conv state equals the bf16 q|k|v projections of the last 3 valid
           inputs (computed on CPU; rel < 1e-2, and the off-by-one shift is far off)
Tolerances: output and ssm rel L2 <= 2e-2, conv state rel L2 <= 1e-2 (bf16 state vs fp32 reference).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.neuron import runtime as rt
from merlin.serving.glm5_flash.neuron.ops import kda as K
from merlin.serving.glm5_flash.neuron.ops.common import rel_err, to_device
from merlin.serving.glm5_flash.reference import ops as rops
from merlin.serving.glm5_flash.reference.model import GLMReference

TOL_OUT = 2e-2
TOL_SSM = 2e-2
TOL_CONV = 1e-2
LOG = "logs/kda/test_results.jsonl"


class Ctx:
    def __init__(self, ref: GLMReference, layer: int, tp: int, dev):
        self.ref, self.layer, self.tp, self.dev = ref, layer, tp, dev
        self.Hl = 64 // tp
        self.C = self.Hl * 128
        t = time.time()
        self.cpu_w = [K.shard_kda(ref.ck, layer, r, tp) for r in range(tp)]
        self.w = [to_device(w, dev) for w in self.cpu_w]
        print(f"[shard] layer {layer} tp {tp}: {time.time() - t:.1f}s", flush=True)
        self.prefill = rt.compile(K.kda_prefill)
        self.decode = rt.compile(K.kda_decode)
        self.results = []

    # --- per-rank device state <-> full reference layout
    def zero_state(self, B=None):
        lead = () if B is None else (B,)
        return [(torch.zeros(*lead, 3, 3 * self.C, dtype=torch.bfloat16).to(self.dev),
                 torch.zeros(*lead, self.Hl, 128, 128, dtype=torch.float32).to(self.dev)) for _ in range(self.tp)]

    def full_state(self, st):
        conv = torch.stack([c.cpu().float().reshape(3, 3, self.Hl, 128) for c, _ in st], 2).reshape(3, 3 * 8192)
        ssm = torch.cat([s.cpu() for _, s in st], 0)
        return conv, ssm

    def run_prefill(self, x, n_valid, st):
        """x [T, 4096] bf16 (bucket), st per-rank (conv, ssm) device -> (partial-sum [T,4096] fp32, new st)."""
        xd = x.to(self.dev)
        nv = torch.tensor(n_valid, dtype=torch.int32).to(self.dev)
        out, new = 0, []
        for r in range(self.tp):
            o, c, s = self.prefill(xd, self.w[r], st[r][0], st[r][1], nv)
            out = out + o.cpu().float()
            new.append((c, s))
        return out, new

    def run_decode(self, x, st):
        xd = x.to(self.dev)
        out, new = 0, []
        slots = torch.arange(x.shape[0], dtype=torch.int32).to(self.dev)  # round 11: the B per-row states as pools
        for r in range(self.tp):
            o, c, s = self.decode(xd, self.w[r], st[r][0], st[r][1], slots)
            out = out + o.cpu().float()
            new.append((c, s))
        return out, new

    def record(self, case, **kw):
        row = dict(layer=self.layer, tp=self.tp, case=case, **kw)
        ok = all(v for k, v in kw.items() if k.startswith("ok"))
        row["pass"] = ok
        self.results.append(row)
        print(("PASS " if ok else "FAIL ") + json.dumps(row), flush=True)
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(row) + "\n")

    def conv_expected(self, x_valid, prev_conv_full):
        """bf16 q|k|v projections of the last 3 valid inputs (full 64-head layout [3, 3*8192]), using the
        previous (device) conv state when fewer than 3 rows are valid."""
        p = f"layers.{self.layer}.self_attn."
        w = torch.cat([self.ref.ck.raw(p + f"{n}_proj.weight") for n in "qkv"], 0).to(torch.bfloat16)
        rows = x_valid[-3:]
        proj = F.linear(rows, w).float() if rows.shape[0] else torch.zeros(0, 3 * 8192)
        return torch.cat([prev_conv_full, proj], 0)[-3:]


def make_inputs(ref: GLMReference, layer: int, n: int, seed: int) -> torch.Tensor:
    """Realistic block inputs: rms_norm(embed(random ids)) with the layer's input_layernorm, bf16."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, ref.cfg.vocab_size if hasattr(ref.cfg, "vocab_size") else 150000, (n,), generator=g)
    emb = ref.w("embed_tokens.weight", torch.bfloat16)[ids].float()
    h = rops.rms_norm(emb, ref.w(f"layers.{layer}.input_layernorm.weight"), ref.cfg.rms_norm_eps)
    return h.to(torch.bfloat16)


def pad_rows(x, T, fill="random", seed=123):
    if x.shape[0] == T:
        return x
    g = torch.Generator().manual_seed(seed)
    extra = torch.randn(T - x.shape[0], x.shape[1], generator=g) if fill == "random" else \
        torch.zeros(T - x.shape[0], x.shape[1])
    return torch.cat([x, extra.to(x.dtype)], 0)


def check_prefill(ctx: Ctx, case, x_valid, T, st, ls, prev_conv_full):
    n = x_valid.shape[0]
    t = time.time()
    out, st = ctx.run_prefill(pad_rows(x_valid, T), n, st)
    dt = time.time() - t
    yr = ctx.ref.kda_block(ctx.layer, x_valid.float(), ls)
    conv, ssm = ctx.full_state(st)
    e_out = rel_err(out[:n], yr)
    e_ssm = rel_err(ssm, ls.ssm)
    e_conv = rel_err(conv, ls.conv)
    exp_conv = ctx.conv_expected(x_valid, prev_conv_full)
    e_sem = rel_err(conv, exp_conv)
    e_shift = rel_err(conv[1:], exp_conv[:-1]) if n >= 2 else None
    finite = bool(torch.isfinite(out).all())
    ctx.record(case, T=T, n_valid=n, out=e_out, ssm=e_ssm, conv=e_conv, conv_sem=e_sem, conv_shift=e_shift,
               run_s=round(dt, 2), ok_out=e_out <= TOL_OUT, ok_ssm=e_ssm <= TOL_SSM, ok_conv=e_conv <= TOL_CONV,
               ok_sem=e_sem <= TOL_CONV and (e_shift is None or e_shift > 0.1), ok_finite=finite)
    return st, conv


def check_decode(ctx: Ctx, case, x, st, ls):
    out, st = ctx.run_decode(x, st)
    yr = ctx.ref.kda_block(ctx.layer, x.float(), ls)
    conv, ssm = ctx.full_state([(c[0], s[0]) for c, s in st])
    e_out, e_ssm, e_conv = rel_err(out, yr), rel_err(ssm, ls.ssm), rel_err(conv, ls.conv)
    ctx.record(case, B=1, out=e_out, ssm=e_ssm, conv=e_conv,
               ok_out=e_out <= TOL_OUT, ok_ssm=e_ssm <= TOL_SSM, ok_conv=e_conv <= TOL_CONV)
    return st


def run_layer_tp(ref, layer, tp, dev, quick=False):
    ctx = Ctx(ref, layer, tp, dev)
    L = layer
    zc = torch.zeros(3, 3 * 8192)
    seeds = iter(range(1000 * layer + 10 * tp, 1000 * layer + 10 * tp + 100))

    # ---- seqA: 64 -> 2048 -> 200/256 -> 2/64 -> 4 decode steps
    lsA = ref.new_state().layers[L]
    stA = ctx.zero_state()
    stA, cA = check_prefill(ctx, "A.prefill64.fresh", make_inputs(ref, L, 64, next(seeds)), 64, stA, lsA, zc)
    if not quick:
        stA, cA = check_prefill(ctx, "A.prefill2048.cont", make_inputs(ref, L, 2048, next(seeds)), 2048, stA, lsA, cA)
    stA, cA = check_prefill(ctx, "A.prefill200in256.cont", make_inputs(ref, L, 200, next(seeds)), 256, stA, lsA, cA)
    stA, cA = check_prefill(ctx, "A.prefill2in64.cont", make_inputs(ref, L, 2, next(seeds)), 64, stA, lsA, cA)
    stA = [(c.unsqueeze(0), s.unsqueeze(0)) for c, s in stA]
    for i in range(4):
        stA = check_decode(ctx, f"A.decode{i}", make_inputs(ref, L, 1, next(seeds)), stA, lsA)

    # ---- fresh sequences
    lsB = ref.new_state().layers[L]
    stB, _ = check_prefill(ctx, "B.prefill200in256.fresh", make_inputs(ref, L, 200, next(seeds)), 256,
                           ctx.zero_state(), lsB, zc)
    if not quick:
        lsC = ref.new_state().layers[L]
        check_prefill(ctx, "C.prefill1500in2048.fresh", make_inputs(ref, L, 1500, next(seeds)), 2048,
                      ctx.zero_state(), lsC, zc)
    lsD = ref.new_state().layers[L]
    stD, _ = check_prefill(ctx, "D.prefill64.fresh", make_inputs(ref, L, 64, next(seeds)), 64, ctx.zero_state(),
                           lsD, zc)

    # ---- batched decode B=3 over rows with different states
    rows = [(stB, lsB, False), (stD, lsD, False), (stA, lsA, True)]
    st3 = [(torch.stack([(st[r][0][0] if b else st[r][0]).cpu() for st, _, b in rows]).to(dev),
            torch.stack([(st[r][1][0] if b else st[r][1]).cpu() for st, _, b in rows]).to(dev)) for r in range(tp)]
    for step in range(2):
        x3 = make_inputs(ref, L, 3, next(seeds))
        out, st3 = ctx.run_decode(x3, st3)
        for b, (_, ls, _) in enumerate(rows):
            yr = ref.kda_block(L, x3[b:b + 1].float(), ls)
            conv, ssm = ctx.full_state([(c[b], s[b]) for c, s in st3])
            e_out, e_ssm, e_conv = rel_err(out[b:b + 1], yr), rel_err(ssm, ls.ssm), rel_err(conv, ls.conv)
            ctx.record(f"batch3.decode{step}.row{b}", B=3, out=e_out, ssm=e_ssm, conv=e_conv,
                       ok_out=e_out <= TOL_OUT, ok_ssm=e_ssm <= TOL_SSM, ok_conv=e_conv <= TOL_CONV)

    # ---- padding invariance (bucket 256, n_valid 200) and n_valid = 0
    x = make_inputs(ref, L, 200, next(seeds))
    st0 = [(c.squeeze(0), s.squeeze(0)) for c, s in stA]  # non-zero initial state
    o1, s1 = ctx.run_prefill(pad_rows(x, 256, "random"), 200, st0)
    o2, s2 = ctx.run_prefill(pad_rows(x, 256, "zero"), 200, st0)
    same_state = all(torch.equal(a[0].cpu(), b[0].cpu()) and torch.equal(a[1].cpu(), b[1].cpu()) for a, b in zip(s1, s2))
    same_out = torch.equal(o1[:200], o2[:200])
    ctx.record("padding.random_vs_zero", T=256, n_valid=200, ok_state_bitwise=same_state, ok_out_bitwise=same_out)
    o3, s3 = ctx.run_prefill(pad_rows(x, 256, "random"), 0, st0)
    unchanged = all(torch.equal(a[0].cpu(), b[0].cpu()) and torch.equal(a[1].cpu(), b[1].cpu()) for a, b in zip(s3, st0))
    ctx.record("padding.n_valid0_unchanged", T=256, n_valid=0, ok_state_bitwise=unchanged,
               ok_finite=bool(torch.isfinite(o3).all()))
    return ctx.results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--tp", type=int, nargs="+", default=[8])
    ap.add_argument("--quick", action="store_true", help="skip the T=2048 cases")
    a = ap.parse_args(argv)
    torch.set_num_threads(16)
    dev = rt.device()
    allres = []
    for layer in a.layers:
        ref = GLMReference(layers=[layer])
        for tp in a.tp:
            allres += run_layer_tp(ref, layer, tp, dev, quick=a.quick)
    bad = [r for r in allres if not r["pass"]]
    print(f"SUMMARY {len(allres) - len(bad)}/{len(allres)} passed", flush=True)
    for r in bad:
        print("FAILED", json.dumps(r))
    return 0 if not bad else 1


def test_kda():  # pytest entry (device required)
    assert main(["--layers", "0", "--tp", "8"]) == 0


if __name__ == "__main__":
    raise SystemExit(main())
