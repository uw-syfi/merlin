"""CPU reference model of GLM-5.3-Flash (text, 45 layers + optional MTP), the correctness oracle.

    m = GLMReference(layers=[0, 1, 2, 3])            # truncated: + final head
    st = m.new_state(); logits = m.forward(ids[:30], st); m.forward(ids[30:31], st)   # incremental
    m.generate(prompt_ids, 32)                        # greedy, all layers

State per sequence (explicit, so prefill can be chunked anywhere):
- KDA layer: `conv` [K-1, 3*8192] (last inputs of the q|k|v short convs), `ssm` [64, 128(k), 128(v)] fp32.
- DSA layer: `latent` [L, 512] (kv_a_layernorm output; the MLA KV cache), `idx_k` [L, 128] (indexer keys after
  k_norm), `idx_gate` [L, 128] (k-pool compression gate scores).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import ops
from .config import TextConfig
from .weights import Checkpoint


@dataclass
class LayerState:
    conv: torch.Tensor | None = None
    ssm: torch.Tensor | None = None
    latent: torch.Tensor | None = None
    idx_k: torch.Tensor | None = None
    idx_gate: torch.Tensor | None = None


@dataclass
class State:
    length: int = 0
    layers: dict[int, LayerState] = field(default_factory=dict)


class GLMReference:
    def __init__(self, layers=None, model_dir=None, dtype=torch.float32, cfg: TextConfig | None = None, ck=None):
        self.cfg = cfg or (TextConfig.from_model_dir(model_dir) if model_dir else TextConfig.from_model_dir())
        self.ck = ck or Checkpoint(self.cfg.model_dir)
        self.dtype = dtype
        self.layers = list(range(self.cfg.num_hidden_layers)) if layers is None else list(layers)
        self._cache: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ weights
    def w(self, name, dtype=None, keep=True):
        dtype = dtype or self.dtype
        key = f"{name}:{dtype}"
        t = self._cache.get(key)
        if t is None:
            t = self.ck.get(name, dtype)
            if keep:
                self._cache[key] = t
        return t

    def expert(self, layer, e):
        p = f"layers.{layer}.mlp.experts.{e}."
        return tuple(self.ck.get(p + n + ".weight", self.dtype) for n in ("gate_proj", "up_proj", "down_proj"))

    # ------------------------------------------------------------------ state
    def new_state(self) -> State:
        c = self.cfg
        st = State()
        for i in self.layers:
            if c.is_dsa(i):
                z = lambda d: torch.zeros(0, d, dtype=self.dtype)  # noqa: E731
                st.layers[i] = LayerState(latent=z(c.kv_lora_rank), idx_k=z(c.idx_head_dim), idx_gate=z(c.idx_head_dim))
            else:
                st.layers[i] = LayerState(
                    conv=torch.zeros(c.kda_conv - 1, 3 * c.kda_dim, dtype=self.dtype),
                    ssm=torch.zeros(c.kda_heads, c.kda_head_dim, c.kda_head_dim, dtype=torch.float32),
                )
        return st

    # ------------------------------------------------------------------ blocks
    def kda_block(self, i, x, ls: LayerState, use_chunked=True):
        c, p = self.cfg, f"layers.{i}.self_attn."
        T, H, D = x.shape[0], c.kda_heads, c.kda_head_dim
        qkv = torch.cat([F.linear(x, self.w(p + n + "_proj.weight")) for n in "qkv"], -1)
        conv_w = torch.cat([self.w(p + n + "_conv1d.weight") for n in "qkv"], 0)  # [3*8192, 1, K]
        qkv, ls.conv = ops.causal_conv(qkv, conv_w, ls.conv)
        q, k, v = (t.reshape(T, H, D) for t in qkv.split(c.kda_dim, -1))
        g = ops.kda_gate(x, self.w(p + "f_a_proj.weight"), self.w(p + "f_b_proj.weight"),
                         self.w(p + "dt_bias", torch.float32), self.w(p + "A_log", torch.float32), c.kda_lower_bound, D)
        beta = torch.sigmoid(F.linear(x, self.w(p + "b_proj.weight"))).float()
        qf, kf = ops.l2norm(q.float()), ops.l2norm(k.float())
        fn = ops.kda_chunked if (use_chunked and T > 1) else ops.kda_recurrent
        o, ls.ssm = fn(qf, kf, v.float(), g, beta, ls.ssm)
        gate = F.linear(F.linear(x, self.w(p + "g_a_proj.weight")), self.w(p + "g_b_proj.weight")).view(T, H, D)
        o = ops.rms_norm_gated(o.to(x.dtype), self.w(p + "o_norm.weight"), gate, c.rms_norm_eps)
        return F.linear(o.reshape(T, -1), self.w(p + "o_proj.weight"))

    def dsa_block(self, i, x, ls: LayerState, positions, trace=None):
        c, p = self.cfg, f"layers.{i}.self_attn."
        T = x.shape[0]
        q_resid = ops.rms_norm(F.linear(x, self.w(p + "q_a_proj.weight")), self.w(p + "q_a_layernorm.weight"), c.rms_norm_eps)
        q = F.linear(q_resid, self.w(p + "q_b_proj.weight")).view(T, c.num_heads, c.qk_head_dim)
        lat = ops.rms_norm(F.linear(x, self.w(p + "kv_a_proj_with_mqa.weight")), self.w(p + "kv_a_layernorm.weight"), c.rms_norm_eps)
        ls.latent = torch.cat([ls.latent, lat], 0)
        # indexer
        ip = p + "indexer."
        iq = F.linear(q_resid, self.w(ip + "wq_b.weight")).view(T, c.idx_heads, c.idx_head_dim)
        ik = ops.layer_norm(F.linear(x, self.w(ip + "wk.weight")), self.w(ip + "k_norm.weight"), self.w(ip + "k_norm.bias"))
        igate = F.linear(x, self.w(ip + "index_kpool_compress_gate"))
        ls.idx_k = torch.cat([ls.idx_k, ik], 0)
        ls.idx_gate = torch.cat([ls.idx_gate, igate], 0)
        pool_k = ops.indexer_pool_keys(ls.idx_k, ls.idx_gate, self.w(ip + "index_kpool_compress_ape"))
        wts = F.linear(x, self.w(ip + "weights_proj.weight")).float() * c.idx_heads ** -0.5
        scores = ops.indexer_scores(iq, wts, pool_k, c.idx_head_dim ** -0.5)
        sel = ops.indexer_select(scores, positions, topk_pools=c.idx_pools, kpool=c.idx_kpool, tail=c.idx_tail)
        if trace is not None:
            trace[f"layers.{i}.dsa.sel"] = sel
        o = ops.sparse_mla_attention(q, ls.latent, self.w(p + "kv_b_proj.weight"), sel, num_heads=c.num_heads,
                                     qk_dim=c.qk_head_dim, v_dim=c.v_head_dim, scale=c.qk_head_dim ** -0.5)
        return F.linear(o, self.w(p + "o_proj.weight"))

    def ffn_block(self, i, x, trace=None):
        c, p = self.cfg, f"layers.{i}.mlp."
        if not c.is_moe(i):
            return ops.mlp(x, self.w(p + "gate_proj.weight"), self.w(p + "up_proj.weight"), self.w(p + "down_proj.weight"), c.swiglu_limit)
        wts, idx = ops.router(x, self.w(p + "gate.weight", torch.float32), self.w(p + "gate.e_score_correction_bias", torch.float32),
                              top_k=c.top_k, scaling=c.routed_scaling_factor, norm=c.norm_topk_prob)
        if trace is not None:
            trace[f"layers.{i}.moe.idx"] = idx
            trace[f"layers.{i}.moe.wts"] = wts
        out = ops.routed_experts(x, wts, idx, lambda e: self.expert(i, e), c.swiglu_limit)
        sp = p + "shared_experts."
        return out + ops.mlp(x, self.w(sp + "gate_proj.weight"), self.w(sp + "up_proj.weight"), self.w(sp + "down_proj.weight"), c.swiglu_limit)

    def hc(self, i, which, streams):
        c, p = self.cfg, f"layers.{i}.hc_{which}_"
        return ops.hc_weights(streams, self.w(p + "fn"), self.w(p + "base", torch.float32), self.w(p + "scale", torch.float32),
                              eps_norm=c.rms_norm_eps, hc_eps=c.hc_eps, iters=c.hc_sinkhorn_iters)

    def layer_forward(self, i, streams, ls, positions, trace=None):
        c = self.cfg
        pre, post, comb = self.hc(i, "attn", streams)
        h = ops.rms_norm(ops.hc_collapse(streams, pre), self.w(f"layers.{i}.input_layernorm.weight"), c.rms_norm_eps)
        a = self.dsa_block(i, h, ls, positions, trace) if c.is_dsa(i) else self.kda_block(i, h, ls)
        streams = ops.hc_expand(a, streams, post, comb)
        pre, post, comb = self.hc(i, "ffn", streams)
        h = ops.rms_norm(ops.hc_collapse(streams, pre), self.w(f"layers.{i}.post_attention_layernorm.weight"), c.rms_norm_eps)
        f = self.ffn_block(i, h, trace)
        streams = ops.hc_expand(f, streams, post, comb)
        if trace is not None:
            trace[f"layers.{i}.attn_out"] = a
            trace[f"layers.{i}.ffn_out"] = f
            trace[f"layers.{i}.out"] = streams
        return streams

    # ------------------------------------------------------------------ model
    def embed(self, ids):
        return F.embedding(ids, self.w("embed_tokens.weight"))

    def head(self, streams):
        h = ops.rms_norm(streams.mean(dim=1), self.w("norm.weight"), self.cfg.rms_norm_eps)
        return F.linear(h, self.w("lm_head.weight")), h

    def forward(self, ids, state: State | None = None, trace=None, last_only=False):
        """ids [T] (one sequence). Returns logits [T, V] (or [1, V]). Updates `state` in place."""
        state = state or self.new_state()
        ids = torch.as_tensor(ids, dtype=torch.long)
        T = ids.shape[0]
        positions = torch.arange(state.length, state.length + T)
        x = self.embed(ids)
        streams = x.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
        if trace is not None:
            trace["embed"] = x
        for i in self.layers:
            streams = self.layer_forward(i, streams, state.layers[i], positions, trace)
        state.length += T
        if last_only:
            streams = streams[-1:]
        logits, hidden = self.head(streams)
        if trace is not None:
            trace["final_hidden"] = hidden
            trace["final_streams"] = streams
        return logits

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens, stop_ids=None, chunk=None):
        stop_ids = set(self.cfg.eos_token_ids if stop_ids is None else stop_ids)
        st = self.new_state()
        prompt = list(prompt)
        step = chunk or len(prompt)
        logits = None
        for s in range(0, len(prompt), step):
            logits = self.forward(prompt[s:s + step], st, last_only=True)
        out = []
        for _ in range(max_new_tokens):
            tok = int(logits[-1].argmax())
            out.append(tok)
            if tok in stop_ids:
                break
            logits = self.forward([tok], st, last_only=True)
        return out
