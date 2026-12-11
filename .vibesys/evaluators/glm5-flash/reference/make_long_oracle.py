"""Long-context CPU FP32 greedy oracle records of the AgentX tasks (reference/long/*.json.xz; from the campaign).

Run once, offline, on the host CPU (never by a job; ~hours with 160 threads), from the repository root:

    PYTHONPATH=. <cpu venv>/bin/python .vibesys/evaluators/glm5-flash/reference/make_long_oracle.py \
        --out .vibesys/evaluators/glm5-flash/reference/long

It writes each record as xz-compressed JSON and `long_hashes.json` (sha256 of the uncompressed JSON, which the
evaluator checks after decompressing). The committed records are the campaign's, byte-identical when decompressed.

Model: `merlin.serving.glm5_flash.reference` (the FP32 oracle of the 8k1k tasks: same weights, same ops). Only the driver
differs, so a 200k-token prompt fits in hours instead of weeks:

- prefill is layer-wise: every layer runs over the whole segment before the next layer (row-wise ops, the mHC mixes
  and the FFN, see all rows at once, so each routed expert is dequantized once per layer and segment); the KDA layers
  run over sub-chunks in order, carrying their state (the reference's own `kda_block`, chunked form);
- the KDA chunked form computes its two intra-chunk decay products as fp64 GEMMs (`kda_chunked_factored`, same WY form
  and recurrence as `ops.kda_chunked`, equal to fp32 rounding);
- DSA attention (`FastRef.dsa_block`) computes the reference's exact indexer scores and its stable top-512 pool
  selection (+ tail) for blocks of rows at once, and the MLA attention in absorbed form (q . W_uk against the latent,
  then W_uv), which is the same sum as the reference's expanded form in a different association order.

`selftest` compares this driver with `GLMReference.forward` (all 45 layers, short prompt) and `FastRef.dsa_block`
with the reference `dsa_block` where the top-512 selection is active (one DSA layer, > 2051 tokens).

Each record is also checked against itself: after greedy decoding (one token per forward), the generated tokens are
fed again as one teacher-forced segment from the post-prompt state (the multi-row path); every generated step must
have the same argmax in both passes, and the record keeps both margins (`margins`, `margins_tf`). The evaluator
compares only the leading steps whose margin is >= its threshold in both passes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from merlin.serving.glm5_flash.reference import ops
from merlin.serving.glm5_flash.reference.config import TextConfig
from merlin.serving.glm5_flash.reference.model import GLMReference, LayerState, State

ROW_BLOCK = 256
KDA_SUB = 8192
_kda_chunked_reference = ops.kda_chunked


def kda_chunked_factored(q, k, v, g, beta, state, chunk=64):
    """`ops.kda_chunked` (same WY form, same recurrence) with the two intra-chunk decay products computed as fp64 GEMMs
    instead of [H, n, 64, 64, 128] elementwise tensors:

        sum_d x[a,d] k[b,d] exp(g[a,d] - g[b,d]) = sum_d (x[a,d] e^(g[a,d]-g0[d])) (k[b,d] e^(g0[d]-g[b,d]))

    with g0 the chunk's middle row. g is a within-chunk cumsum of per-token log decays in (-5, 0) (gate_lower_bound
    -5), so every factor stays within e^(+-165), far inside fp64; the result is rounded to fp32 like the reference's.
    Agrees with ops.kda_chunked to fp32 rounding (selftest); ~10x faster at 8k rows."""
    T, H, Dk = k.shape
    Dv = v.shape[-1]
    scale = Dk ** -0.5
    pad = (chunk - T % chunk) % chunk
    tr = lambda x: x.transpose(0, 1).float()  # noqa: E731
    q, k, v, g, beta = tr(q), tr(k), tr(v), tr(g), beta.transpose(0, 1).float()
    q = F.pad(q, (0, 0, 0, pad)) * scale
    k, v, g = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad)), F.pad(g, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    n = (T + pad) // chunk
    v_beta, k_beta = v * beta[..., None], k * beta[..., None]
    q, k, v, g, k_beta, v_beta = [x.reshape(H, n, chunk, x.shape[-1]) for x in (q, k, v, g, k_beta, v_beta)]
    g = g.cumsum(-2)
    mask = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 0)
    strict = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool), 1)
    gd = g.double()
    g0 = gd[:, :, chunk // 2: chunk // 2 + 1, :]
    up, down = (gd - g0).exp(), (g0 - gd).exp()
    kd = k.double() * down
    attn = -(k_beta.double() * up @ kd.transpose(-1, -2)).float().masked_fill(mask, 0)
    intra = (q.double() * up @ kd.transpose(-1, -2)).float().masked_fill(strict, 0)
    del gd, g0, up, down, kd
    for i in range(1, chunk):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk)
    v = attn @ v_beta
    k_cum = attn @ (k_beta * g.exp())
    S = state.clone().float()
    o = torch.zeros_like(v)
    for i in range(n):
        qi, ki, vi, gi = q[:, i], k[:, i], v[:, i], g[:, i]
        inter = (qi * gi.exp()) @ S
        v_new = vi - k_cum[:, i] @ S
        o[:, i] = inter + intra[:, i] @ v_new
        S = S * gi[:, -1].exp().unsqueeze(-1) + (ki * (gi[:, -1:] - gi).exp()).transpose(-1, -2) @ v_new
    o = o.reshape(H, -1, Dv)[:, :T].transpose(0, 1)
    return o, S




class FastRef(GLMReference):
    """The reference model with a row-blocked, absorbed DSA block and a layer-wise prefill driver."""

    def dsa_block(self, i, x, ls: LayerState, positions, trace=None):
        c, p = self.cfg, f"layers.{i}.self_attn."
        T = x.shape[0]
        q_resid = ops.rms_norm(F.linear(x, self.w(p + "q_a_proj.weight")), self.w(p + "q_a_layernorm.weight"), c.rms_norm_eps)
        q = F.linear(q_resid, self.w(p + "q_b_proj.weight")).view(T, c.num_heads, c.qk_head_dim)
        lat = ops.rms_norm(F.linear(x, self.w(p + "kv_a_proj_with_mqa.weight")), self.w(p + "kv_a_layernorm.weight"), c.rms_norm_eps)
        ls.latent = torch.cat([ls.latent, lat], 0)
        ip = p + "indexer."
        iq = F.linear(q_resid, self.w(ip + "wq_b.weight")).view(T, c.idx_heads, c.idx_head_dim)
        ik = ops.layer_norm(F.linear(x, self.w(ip + "wk.weight")), self.w(ip + "k_norm.weight"), self.w(ip + "k_norm.bias"))
        igate = F.linear(x, self.w(ip + "index_kpool_compress_gate"))
        ls.idx_k = torch.cat([ls.idx_k, ik], 0)
        ls.idx_gate = torch.cat([ls.idx_gate, igate], 0)
        pool_k = ops.indexer_pool_keys(ls.idx_k, ls.idx_gate, self.w(ip + "index_kpool_compress_ape"))
        wts = F.linear(x, self.w(ip + "weights_proj.weight")).float() * c.idx_heads ** -0.5
        w_kv_b = self.w(p + "kv_b_proj.weight").view(c.num_heads, c.qk_head_dim + c.v_head_dim, c.kv_lora_rank)
        w_uk, w_uv = w_kv_b[:, :c.qk_head_dim, :], w_kv_b[:, c.qk_head_dim:, :]
        scale = c.qk_head_dim ** -0.5
        P, K = c.idx_kpool, c.idx_pools
        smax = K * P + P - 1
        out = torch.empty(T, c.num_heads, c.v_head_dim, dtype=x.dtype)
        latent = ls.latent
        for r0 in range(0, T, ROW_BLOCK):
            r1 = min(T, r0 + ROW_BLOCK)
            pos = positions[r0:r1]
            R = r1 - r0
            vis = (pos + 1) // P                                                     # visible complete pools
            n = pool_k.shape[0]
            if n > 0 and int(vis.max()) > K:
                s = ops.indexer_scores(iq[r0:r1], wts[r0:r1], pool_k, c.idx_head_dim ** -0.5)  # [R, n] fp32
                s = s.masked_fill(torch.arange(n)[None, :] >= vis[:, None], float("-inf"))
                top = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :K]
            else:
                top = torch.arange(K).expand(R, K)
            keep = top < vis[:, None]                                                  # rows with <= K pools keep all
            top = torch.where(keep, top, torch.full_like(top, n + K))                 # push unused slots last
            top = torch.sort(top, dim=-1).values
            keep = top < vis[:, None]
            toks = (top[:, :, None] * P + torch.arange(P)).reshape(R, K * P)
            tmask = keep[:, :, None].expand(R, K, P).reshape(R, K * P)
            tc = (pos + 1) % P
            tail = (pos + 1 - tc)[:, None] + torch.arange(P - 1)[None, :]
            tail_mask = torch.arange(P - 1)[None, :] < tc[:, None]
            idx = torch.cat([toks, tail], 1)
            mask = torch.cat([tmask, tail_mask], 1)
            idx = torch.where(mask, idx, torch.zeros_like(idx))
            assert idx.shape[1] == smax
            g = latent[idx]                                                            # [R, S, rank]
            ql = torch.einsum("rhd,hdc->rhc", q[r0:r1], w_uk)                        # [R, H, rank]
            logits = torch.einsum("rhc,rsc->rhs", ql, g) * scale
            logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
            prob = torch.softmax(logits.float(), dim=-1).to(x.dtype)
            ctx = torch.einsum("rhs,rsc->rhc", prob, g)
            out[r0:r1] = torch.einsum("rhc,hdc->rhd", ctx, w_uv)
        return F.linear(out.reshape(T, -1), self.w(p + "o_proj.weight"))

    # ------------------------------------------------------------------ layer-wise segment forward
    @torch.no_grad()
    def segment(self, ids, state: State, last_only=False, log=None):
        """Forward `ids` from `state` (updated in place), one layer at a time over the whole segment. Returns logits."""
        c = self.cfg
        ids = torch.as_tensor(ids, dtype=torch.long)
        T = ids.shape[0]
        positions = torch.arange(state.length, state.length + T)
        streams = self.embed(ids).unsqueeze(1).expand(-1, c.hc_mult, -1).contiguous()
        t0 = time.time()
        for i in self.layers:
            ls = state.layers[i]
            pre, post, comb = self.hc(i, "attn", streams)
            h = ops.rms_norm(ops.hc_collapse(streams, pre), self.w(f"layers.{i}.input_layernorm.weight"), c.rms_norm_eps)
            sub = T if c.is_dsa(i) else KDA_SUB
            a = torch.cat([self.dsa_block(i, h[s:s + sub], ls, positions[s:s + sub]) if c.is_dsa(i)
                           else self.kda_block(i, h[s:s + sub], ls) for s in range(0, T, sub)], 0)
            streams = ops.hc_expand(a, streams, post, comb)
            del a, h, pre, post, comb
            pre, post, comb = self.hc(i, "ffn", streams)
            h = ops.rms_norm(ops.hc_collapse(streams, pre), self.w(f"layers.{i}.post_attention_layernorm.weight"), c.rms_norm_eps)
            f = self.ffn_block(i, h)
            streams = ops.hc_expand(f, streams, post, comb)
            del f, h, pre, post, comb
            if log and T > 1:
                log(f"  layer {i} done ({T} rows, {time.time() - t0:.0f} s)")
        state.length += T
        if last_only:
            streams = streams[-1:]
        logits, _ = self.head(streams)
        return logits


def margin_top(logits_row):
    top = torch.topk(logits_row.float(), 2)
    return int(top.indices[0]), float(top.values[0] - top.values[1])


# ---------------------------------------------------------------------------------------------- prompts
WORDS = ("alpha beta gamma delta sigma kappa omega lambda theta vector buffer cursor packet socket parser lexer token "
         "frame stream window cache index shard queue batch tensor kernel matrix router branch commit patch merge "
         "config option record schema column filter mapper reducer worker thread signal handler client server").split()
VAULTS = ("AMBER", "COBALT", "JUNIPER", "SAFFRON", "TUNDRA", "VIOLET", "ZEPHYR", "MAGENTA")


def filler_lines(rnd, n):
    out = []
    for _ in range(n):
        a, b, cc = rnd.choice(WORDS), rnd.choice(WORDS), rnd.choice(WORDS)
        k = rnd.randrange(7)
        if k == 0:
            out.append(f"def {a}_{b}_{rnd.randrange(1000)}(x, y):\n    return x * {rnd.randrange(97)} + y - {rnd.randrange(89)}\n")
        elif k == 1:
            out.append(f"class {a.title()}{b.title()}:\n    {cc} = {rnd.randrange(10000)}\n")
        elif k == 2:
            out.append(f"for {a} in range({rnd.randrange(64)}):\n    {b}.append({a} % {rnd.randrange(1, 13)})\n")
        elif k == 3:
            out.append(f"# {a} {b} {cc}: update the {rnd.choice(WORDS)} before the {rnd.choice(WORDS)} is flushed\n")
        elif k == 4:
            out.append(f"if {a}_{b} > {rnd.randrange(512)}:\n    raise ValueError('{cc} overflow')\n")
        elif k == 5:
            out.append(f"{a}_{b} = {{'{cc}': {rnd.randrange(100)}, '{rnd.choice(WORDS)}': {rnd.randrange(100)}}}\n")
        else:
            out.append(f"assert {a}.{b}({rnd.randrange(32)}) == {rnd.randrange(32)}, '{cc}'\n")
    return out


def context(tok, rnd, n_tokens):
    """Filler lines totalling about n_tokens tokens (measured with the model tokenizer in blocks)."""
    lines, count = [], 0
    while count < n_tokens:
        block = filler_lines(rnd, 64)
        count += len(tok("".join(block), add_special_tokens=False).input_ids)
        lines.extend(block)
    return lines


HEAD = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>"
CHAT_KWARGS = {"reasoning_effort": "low"}   # each case's chat twin renders to a prefix of its completions text (up to <think>)
CHAT_NEW = 16
ASSIST = "<|assistant|><think></think>"


def rid(rnd):
    return "".join(rnd.choice("0123456789abcdef") for _ in range(12))


def needle(name, code):
    return f"# NOTE: the access code for vault {name} is {code}.\n"


def answer_opening(name):
    return f"The access code for vault {name} is"


def question(name):
    return f"\nWhat is the access code for vault {name}? Answer with the number only."


def build_cases(tok):
    """Deterministic case texts. Sessions: d16k (rid twins), d64k (turn 1, follow-up turn, mid-turn divergence),
    d200k. Every text is a raw completions prompt in the model's own template (closed think block)."""
    rnd = random.Random(20261127)
    cases = []
    # d16k rid twins: identical text except the [rid:] marker; the answer is the marker itself
    lines = context(tok, rnd, 16000)
    body = "".join(lines)
    q_rid = "\nRepeat the tag in square brackets at the very beginning of this message exactly. Answer with the tag only."
    for nm in ("d16k_rid_a", "d16k_rid_b"):
        r = rid(rnd)
        u = f"[rid:{r}]\n\n" + body + q_rid
        # the answer's opening "[rid:" is part of the completions prompt (the first answer token was a near-tie)
        cases.append(dict(name=nm, session=nm, turn=1, rid=r, prompt_text=HEAD + u + ASSIST + "[rid:", new=8, answer=r,
                          messages=[dict(role="user", content=u)]))
    # d16k needle (also the determinism case)
    lines = context(tok, rnd, 16000)
    code = str(rnd.randrange(100000, 999999))
    lines.insert(len(lines) // 2, needle(VAULTS[0], code))
    r = rid(rnd)
    u = f"[rid:{r}]\n\n" + "".join(lines) + question(VAULTS[0])
    cases.append(dict(name="d16k_needle", session="d16k_needle", turn=1, rid=r, prompt_text=HEAD + u + ASSIST, new=8,
                      answer=code, messages=[dict(role="user", content=u)]))
    # d64k session: turn 1, follow-up turn (canned assistant text, new user message), mid-turn divergence
    lines = context(tok, rnd, 64000)
    code_a = str(rnd.randrange(100000, 999999))
    at = int(len(lines) * 0.8)
    lines_a = lines[:at] + [needle(VAULTS[1], code_a)] + lines[at:]
    r = rid(rnd)
    u1 = f"[rid:{r}]\n\n" + "".join(lines_a) + question(VAULTS[1])
    t1 = HEAD + u1 + ASSIST
    cases.append(dict(name="d64k_t1", session="d64k", turn=1, rid=r, prompt_text=t1, new=8, answer=code_a,
                      messages=[dict(role="user", content=u1)]))
    more = context(tok, rnd, 3000)
    code_b = str(rnd.randrange(100000, 999999))
    more.insert(len(more) // 2, needle(VAULTS[2], code_b))
    canned = "Noted, I will keep reviewing the repository."
    u2 = "Here is the next part of the repository:\n\n" + "".join(more) + question(VAULTS[2])
    # the follow-up turn's first answer token was a near-tie: its completions prompt opens the answer sentence
    t2 = t1 + canned + "<|user|>" + u2 + ASSIST + answer_opening(VAULTS[2])
    cases.append(dict(name="d64k_t2", session="d64k", turn=2, rid=r, prompt_text=t2, new=8, answer=code_b,
                      messages=[dict(role="user", content=u1), dict(role="assistant", content=canned),
                                dict(role="user", content=u2)]))
    cut = int(len(lines) * 0.6)                       # divergence inside the turn, before vault 1's needle
    code_c = str(rnd.randrange(100000, 999999))
    tail = context(tok, rnd, int(64000 * 0.4))
    tail.insert(int(len(tail) * 0.5), needle(VAULTS[1], code_c))
    ud = f"[rid:{r}]\n\n" + "".join(lines[:cut]) + "".join(tail) + question(VAULTS[1])
    cases.append(dict(name="d64k_div", session="d64k", turn="div", rid=r,
                      prompt_text=HEAD + ud + ASSIST + answer_opening(VAULTS[1]), new=8,
                      answer=code_c, messages=[dict(role="user", content=ud)]))
    # d200k needle at 25 % depth
    lines = context(tok, rnd, 200000)
    code = str(rnd.randrange(100000, 999999))
    lines.insert(len(lines) // 4, needle(VAULTS[3], code))
    r = rid(rnd)
    u = f"[rid:{r}]\n\n" + "".join(lines) + question(VAULTS[3])
    cases.append(dict(name="d200k_needle", session="d200k", turn=1, rid=r, prompt_text=HEAD + u + ASSIST, new=8,
                      answer=code, messages=[dict(role="user", content=u)]))
    for cs in cases:
        cs["kind"] = "completion"
        cs["prompt_ids"] = tok(cs["prompt_text"], add_special_tokens=False).input_ids
        chat_text = tok.apply_chat_template(cs["messages"], add_generation_prompt=True, tokenize=False, **CHAT_KWARGS)
        assert cs["prompt_text"].startswith(chat_text + "</think>"), cs["name"]
        cs["chat_prompt_ids"] = tok(chat_text, add_special_tokens=False).input_ids
        assert cs["chat_prompt_ids"] == cs["prompt_ids"][:len(cs["chat_prompt_ids"])], cs["name"]
    return cases


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def decode(m, state, logits, n, log):
    outs, margins = [], []
    for s in range(n):
        tok_id, mg = margin_top(logits[-1])
        outs.append(tok_id)
        margins.append(mg)
        if s + 1 < n:
            logits = m.segment([tok_id], state, last_only=True)
        log(f"  step {s}: {tok_id} margin {mg:.3f}")
    return outs, margins


def teacher_forced(m, state_after_prompt, first_logits, outs):
    st = copy.deepcopy(state_after_prompt)
    lg = m.segment(outs[:-1], st) if len(outs) > 1 else torch.empty(0, first_logits.shape[-1])
    rows = [first_logits[-1]] + [lg[k] for k in range(lg.shape[0])]
    res = [margin_top(r) for r in rows]
    return [t for t, _ in res], [mg for _, mg in res]


def use_hoisted_kda():
    ops.kda_chunked = kda_chunked_factored   # this process only; GLMReference.kda_block looks it up at call time


def main():
    use_hoisted_kda()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--threads", type=int, default=160)
    ap.add_argument("--texts-only", action="store_true")
    ap.add_argument("--prefill-only", default="", help="cases whose prompt state is built but not decoded or written")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = TextConfig.from_model_dir()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = build_cases(tok)
    for cs in cases:
        print(cs["name"], len(cs["prompt_ids"]), "tokens", flush=True)
    if a.texts_only:
        return
    m = FastRef(cfg=cfg)

    def log(s):
        print(time.strftime("%H:%M:%S"), s, flush=True)

    only = set(a.only.split(",")) if a.only else None
    sessions = {}
    for cs in cases:
        sessions.setdefault(cs["session"], []).append(cs)
    for sname, group in sessions.items():
        if only and not any(cs["name"] in only for cs in group):
            continue
        base = group[0]
        states = {}  # name -> (state after prompt, logits of last prompt row)
        for cs in group:
            t0 = time.time()
            ids = cs["prompt_ids"]
            # extend from the deepest earlier prompt of the session that is a token prefix of this one
            best, start = None, 0
            for prev in group:
                if prev["name"] in states:
                    n = lcp(prev["prompt_ids"], ids)
                    if n > start and n < len(ids):
                        best, start = prev, n
            if best is not None and start == len(best["prompt_ids"]):
                st = copy.deepcopy(states[best["name"]][0])
                log(f"{cs['name']}: extend {best['name']} ({start} tokens) by {len(ids) - start}")
            elif best is not None:
                st = copy.deepcopy(states[best["name"] + "@lcp"][0]) if best["name"] + "@lcp" in states else None
                if st is None or st.length != start:
                    st = m.new_state()
                    log(f"{cs['name']}: divergence at {start}; prefill [0, {start}) again")
                    m.segment(ids[:start], st, log=log)
                log(f"{cs['name']}: divergence at {start} from {best['name']}; prefill the remaining {len(ids) - start}")
            else:
                st = m.new_state()
                start = 0
            cl = len(cs["chat_prompt_ids"])                   # chat twin: the prompt up to <think> (a prefix)
            assert start < cl < len(ids)
            logits_chat = m.segment(ids[start:cl], st, last_only=True, log=log)
            st_chat = copy.deepcopy(st)
            logits = m.segment(ids[cl:], st, last_only=True)
            states[cs["name"]] = (copy.deepcopy(st), logits)
            if cs["name"] in a.prefill_only.split(","):
                log(f"{cs['name']}: prompt state built (prefill only, no record)")
                continue
            c_outs, c_margins = decode(m, copy.deepcopy(st_chat), logits_chat, CHAT_NEW, log)
            c_tf_ids, c_tf_margins = teacher_forced(m, st_chat, logits_chat, c_outs)
            del st_chat
            chat = dict(messages=cs["messages"], kwargs=CHAT_KWARGS, prompt_ids=ids[:cl], output_ids=c_outs,
                        margins=c_margins, output_ids_tf=c_tf_ids, margins_tf=c_tf_margins,
                        output_text=tok.decode(c_outs), tf_agree=[x == y for x, y in zip(c_outs, c_tf_ids)])
            log(f"{cs['name']} chat: {json.dumps(chat['output_text'], ensure_ascii=False)} margins "
                f"{[round(x, 2) for x in c_margins]} tf_agree {chat['tf_agree']}")
            outs, margins = decode(m, st, logits, cs["new"], log)
            del st
            tf_ids, tf_margins = teacher_forced(m, states[cs["name"]][0], logits, outs)
            rec = dict({k: v for k, v in cs.items() if k not in ("messages", "chat_prompt_ids")}, output_ids=outs, margins=margins,
                       output_ids_tf=tf_ids, margins_tf=tf_margins, chat=chat,
                       output_text=tok.decode(outs), prompt_tokens=len(ids), prefill_reused=start,
                       seconds=round(time.time() - t0, 1))
            agree = [x == y for x, y in zip(outs, tf_ids)]
            rec["tf_agree"] = agree
            (out / f"{cs['name']}.json").write_text(json.dumps(rec, ensure_ascii=False))
            log(f"{cs['name']}: {json.dumps(rec['output_text'], ensure_ascii=False)} answer {cs['answer']!r} "
                f"margins {[round(x, 2) for x in margins]} tf_agree {agree} ({rec['seconds']} s)")
    import lzma
    for p in sorted(out.glob("*.json")):
        (out / (p.name + ".xz")).write_bytes(lzma.compress(p.read_bytes(), preset=9 | lzma.PRESET_EXTREME))
        p.unlink()
    hashes = {p.name[:-3]: hashlib.sha256(lzma.decompress(p.read_bytes())).hexdigest()
              for p in sorted(out.glob("*.json.xz"))}
    (out.parent / "long_hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")


def selftest():
    """FastRef vs GLMReference: (1) all 45 layers on a short prompt (segment vs forward); (2) one DSA layer's block
    with the top-512 selection active (2600 tokens)."""
    torch.set_num_threads(160)
    cfg = TextConfig.from_model_dir()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    rnd = random.Random(5)
    text = HEAD + "[rid:0123456789ab]\n\n" + "".join(filler_lines(rnd, 40)) + question("AMBER") + ASSIST
    ids = tok(text, add_special_tokens=False).input_ids[:600]
    ref, fast = GLMReference(cfg=cfg), FastRef(cfg=cfg)
    t = time.time()
    a = ref.forward(ids, ref.new_state())
    print("reference forward", len(ids), "tokens", round(time.time() - t, 1), "s", flush=True)
    t = time.time()
    st = fast.new_state()
    b = fast.segment(ids[:333], st)
    b = torch.cat([b, fast.segment(ids[333:], st)], 0)
    print("fast segment", round(time.time() - t, 1), "s", flush=True)
    err = ((a - b).abs().max() / a.abs().max()).item()
    same = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"full model: max rel err {err:.3e}, argmax agreement {same:.4f}", flush=True)
    assert err < 1e-3 and same > 0.995, (err, same)
    li = cfg.dsa_layers[0]
    ids2 = torch.as_tensor(tok("".join(filler_lines(rnd, 300)), add_special_tokens=False).input_ids[:2600])
    x = torch.randn(len(ids2), cfg.hidden_size) * 0.5
    pos = torch.arange(len(ids2))
    s1, s2 = ref.new_state().layers[li], fast.new_state().layers[li]
    t = time.time()
    y1 = torch.cat([GLMReference.dsa_block(ref, li, x[:2000], s1, pos[:2000]),
                    GLMReference.dsa_block(ref, li, x[2000:], s1, pos[2000:])], 0)
    print("reference dsa_block", round(time.time() - t, 1), "s", flush=True)
    y2 = torch.cat([fast.dsa_block(li, x[:2000], s2, pos[:2000]), fast.dsa_block(li, x[2000:], s2, pos[2000:])], 0)
    err = ((y1 - y2).abs().max() / y1.abs().max()).item()
    print(f"dsa layer {li}: max rel err {err:.3e} over {len(ids2)} rows (selection active from row 2051)", flush=True)
    assert err < 1e-4, err
    torch.manual_seed(0)
    T, H, D = 8192 + 37, cfg.kda_heads, cfg.kda_head_dim
    q, k = ops.l2norm(torch.randn(T, H, D)), ops.l2norm(torch.randn(T, H, D))
    v, beta, s0 = torch.randn(T, H, D), torch.rand(T, H), torch.randn(H, D, D) * 0.1
    g = cfg.kda_lower_bound * torch.sigmoid(torch.randn(T, H, D) * 2)
    o1, s1 = _kda_chunked_reference(q, k, v, g, beta, s0)
    o2, s2 = kda_chunked_factored(q, k, v, g, beta, s0)
    err = max(((o1 - o2).abs().max() / o1.abs().max()).item(), ((s1 - s2).abs().max() / s1.abs().max()).item())
    print(f"kda_chunked_factored vs ops.kda_chunked: max rel err {err:.3e} ({T} rows)", flush=True)
    assert err < 1e-5, err
    print("SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        main()
