"""Qwen3.8-Flash-Next text model (CPU reference) with explicit incremental state.

Decoder layer (fork: nvidia/model.py:276-331, with every delayed HC combine
materialised in place -- see ops/hyperconnection.py)::

    [PLE layer only] streams = ple_block(streams)
    x, inj  = hc_mix(streams, attn_hyper_connection)
    y       = GDN(x)  or  QSA(x)
    streams = hc_combine(streams, y, inj)
    x, inj  = hc_mix(streams, mlp_hyper_connection)
    y       = MoE(x)
    streams = hc_combine(streams, y, inj)

Model: streams = embed(ids) repeated to HC streams; layers; sample =
hc_mix(streams, hyper_connection_mixer) (no inject, no final norm); logits =
lm_head(sample) (nvidia/model.py:489-590).

``forward(ids, state=None)`` runs a full sequence from position 0 with no
cache. ``forward(ids, state)`` continues a sequence from ``state.seq_len`` and
updates ``state`` in place (prefill chunk or decode step).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .config import DEFAULT_MODEL_DIR, TextConfig
from .ops import gdn as gdn_ops
from .ops import moe as moe_ops
from .ops import ple as ple_ops
from .ops import qsa as qsa_ops
from .ops.head import embed, lm_head
from .ops.hyperconnection import hc_combine, hc_mix
from .ops.rope import rope_cos_sin
from .weights import TEXT_PREFIX, Checkpoint, ShardedRowTable


# ----------------------------------------------------------------------------- state
@dataclass
class GDNState:
    conv: torch.Tensor  # [C, K-1]
    ssm: torch.Tensor  # [HV, dk, dv] fp32


@dataclass
class QSAState:
    k: torch.Tensor  # [S, Hkv, D] post norm + RoPE
    v: torch.Tensor  # [S, Hkv, D]
    raw_k: torch.Tensor  # [S, Dk] indexer raw keys
    comp_k: torch.Tensor  # [S // ratio, Dk] indexer compressed keys


@dataclass
class PLEState:
    conv: torch.Tensor  # [HC*H, (K-1)*dilation]
    ngram_context: torch.Tensor  # [ngram_size-1] last tokens (EOS-padded)


@dataclass
class ModelState:
    seq_len: int = 0
    layers: dict = field(default_factory=dict)  # layer_idx -> {"mixer": ..., "ple": ...}

    def nbytes(self) -> int:
        n = 0
        for d in self.layers.values():
            for s in d.values():
                for t in vars(s).values():
                    n += t.numel() * t.element_size()
        return n


# ----------------------------------------------------------------------------- weights
def _hc_weights(ckpt: Checkpoint, prefix: str, dtype: torch.dtype, with_inject: bool) -> dict:
    w = {
        "norm": ckpt.get(f"{prefix}.hc_norm.weight", dtype),
        "down": ckpt.get(f"{prefix}.input_mix_weight_down.weight", dtype),
        "up": ckpt.get(f"{prefix}.input_mix_weight_up.weight", dtype),
        "inject": None,
    }
    if with_inject:
        w["inject"] = ckpt.get(f"{prefix}.block_inject_weight.weight", dtype)
    return w


def load_layer_weights(
    ckpt: Checkpoint, cfg: TextConfig, prefix: str, layer_type_attention: bool, dtype: torch.dtype,
    with_ple: bool,
) -> dict:
    """Weights of one decoder layer. Routed experts stay BF16 (cast per use)."""
    g = lambda n: ckpt.get(f"{prefix}.{n}", dtype)  # noqa: E731
    w: dict = {
        "attn_hc": _hc_weights(ckpt, f"{prefix}.attn_hyper_connection", dtype, True),
        "mlp_hc": _hc_weights(ckpt, f"{prefix}.mlp_hyper_connection", dtype, True),
        "moe": {
            "gate": g("mlp.gate.weight"),
            "gate_up": ckpt.get(f"{prefix}.mlp.experts.gate_up_proj"),
            "down": ckpt.get(f"{prefix}.mlp.experts.down_proj"),
            "sh_gate": g("mlp.shared_expert.gate_proj.weight"),
            "sh_up": g("mlp.shared_expert.up_proj.weight"),
            "sh_down": g("mlp.shared_expert.down_proj.weight"),
            "sh_gate_w": g("mlp.shared_expert_gate.weight"),
        },
    }
    if layer_type_attention:
        w["qsa"] = {
            n: g(f"self_attn.{n}.weight")
            for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        }
        w["qsa"]["idx_qk"] = g("self_attn.indexer.index_qk_proj.weight")
        w["qsa"]["idx_q_ln"] = g("self_attn.indexer.q_layernorm.weight")
        w["qsa"]["idx_k_ln"] = g("self_attn.indexer.k_layernorm.weight")
    else:
        w["gdn"] = {
            "qkv": g("linear_attn.in_proj_qkv.weight"),
            "z": g("linear_attn.in_proj_z.weight"),
            "b": g("linear_attn.in_proj_b.weight"),
            "a": g("linear_attn.in_proj_a.weight"),
            "conv": g("linear_attn.conv1d.weight").squeeze(1),
            "A_log": ckpt.get(f"{prefix}.linear_attn.A_log", torch.float32),
            "dt_bias": ckpt.get(f"{prefix}.linear_attn.dt_bias", torch.float32),
            "norm": g("linear_attn.norm.weight"),
            "out": g("linear_attn.out_proj.weight"),
        }
    if with_ple:
        p = f"{prefix}.ple"
        w["ple"] = {
            "key": g("ple.key_proj.weight"),
            "value": g("ple.value_proj.weight"),
            "norm_key": g("ple.norm_key.weight"),
            "norm_query": g("ple.norm_query.weight"),
            "norm_conv": g("ple.norm_conv.weight"),
            "conv": g("ple.conv1d.weight").squeeze(1),
            "multipliers": ckpt.get(f"{p}.ple_embedding.layer_multipliers").long(),
            "sizes": ckpt.get(f"{p}.ple_embedding.ngram_heads_vocab_sizes").long(),
            "offsets": ckpt.get(f"{p}.ple_embedding.ngram_heads_offsets").long(),
            "table": ShardedRowTable(ckpt, f"{p}.ple_embedding.ngram_embedding", cfg.split_ngram_parts),
        }
    return w


# ----------------------------------------------------------------------------- model
class FlashNextReference:
    """CPU reference of the Qwen3.8-Flash-Next text model.

    Args:
        model_dir: checkpoint directory.
        layers: checkpoint layer indices to run, in order (default: all). A
            truncated list (e.g. ``[0, 1, 2, 3]``) still runs the final mixer
            and lm_head, for fast tests.
        dtype: compute dtype (fp32 default: BF16 weights upcast once).
        verbose: print load progress.
    """

    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL_DIR,
        layers: list[int] | None = None,
        dtype: torch.dtype = torch.float32,
        load_head: bool = True,
        verbose: bool = False,
    ):
        self.cfg = TextConfig.from_model_dir(model_dir)
        self.ckpt = Checkpoint(model_dir)
        self.dtype = dtype
        self.layer_ids = list(range(self.cfg.num_hidden_layers)) if layers is None else list(layers)
        cfg, P = self.cfg, TEXT_PREFIX
        t0 = time.time()
        self.embed_w = self.ckpt.get(f"{P}embed_tokens.weight", dtype)
        self.layers: dict[int, dict] = {}
        for i in self.layer_ids:
            self.layers[i] = load_layer_weights(
                self.ckpt, cfg, f"{P}layers.{i}", cfg.is_attention(i), dtype, i in cfg.ple_layer_ids
            )
            if verbose:
                print(f"loaded layer {i} ({time.time() - t0:.0f}s)", flush=True)
        self.final_hc = _hc_weights(self.ckpt, f"{P}hyper_connection_mixer", dtype, False)
        self.lm_head_w = self.ckpt.get("lm_head.weight", dtype) if load_head else None

    # ------------------------------------------------------------------ state
    def new_state(self) -> ModelState:
        return ModelState()

    # ------------------------------------------------------------------ blocks
    def gdn_block(self, x, w, st: GDNState | None, mode: str | None):
        cfg = self.cfg
        mixed, z, b, a = gdn_ops.gdn_in_proj(x, w["qkv"], w["z"], w["b"], w["a"], cfg.gdn_v_dim)
        mixed, conv_state = gdn_ops.gdn_causal_conv1d(mixed, w["conv"], st.conv if st else None)
        q, k, v = gdn_ops.gdn_split_qkv(
            mixed, cfg.gdn_num_k_heads, cfg.gdn_num_v_heads, cfg.gdn_k_dim, cfg.gdn_v_dim
        )
        g, beta = gdn_ops.gdn_gating(a, b, w["A_log"], w["dt_bias"])
        scale = cfg.gdn_k_dim**-0.5
        if mode is None:
            mode = "recurrent" if (st is not None and x.shape[0] == 1) else "chunked"
        core = gdn_ops.gdn_recurrent if mode == "recurrent" else gdn_ops.gdn_chunked
        o, ssm = core(q, k, v, g, beta, st.ssm if st else None, scale)
        y = gdn_ops.gdn_output(o, z, w["norm"], w["out"], cfg.rms_norm_eps, cfg.gdn_output_gate, x.dtype)
        return y, GDNState(conv=conv_state, ssm=ssm)

    def qsa_block(self, x, w, st: QSAState | None, start: int, cos, sin, trace=None, tag=""):
        cfg = self.cfg
        eps = cfg.rms_norm_eps
        T = x.shape[0]
        q, k, v, gate = qsa_ops.qsa_project(
            x, w["q_proj"], w["k_proj"], w["v_proj"], w["q_norm"], w["k_norm"], cos, sin,
            cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, eps,
        )
        q_idx, raw_k = qsa_ops.indexer_project(
            x, w["idx_qk"], w["idx_q_ln"], cos, sin, cfg.idx_num_heads, cfg.idx_head_dim, eps
        )
        if st is not None:
            k_all, v_all = torch.cat([st.k, k]), torch.cat([st.v, v])
            raw_all, comp_old = torch.cat([st.raw_k, raw_k]), st.comp_k
        else:
            k_all, v_all, raw_all = k, v, raw_k
            comp_old = raw_k.new_zeros(0, cfg.idx_head_dim)
        r = cfg.idx_ratio
        end = start + T
        b0, b1 = start // r, end // r  # blocks completed by this step: [b0, b1)
        if b1 > b0:
            groups = raw_all[b0 * r : b1 * r].reshape(b1 - b0, r, -1)
            fc, fs = rope_cos_sin(torch.arange(b0, b1) * r, cfg.rotary_dim, cfg.rope_theta)
            comp_new = qsa_ops.indexer_compress(groups, fc, fs, w["idx_k_ln"], eps)
            comp_all = torch.cat([comp_old, comp_new])
        else:
            comp_all = comp_old
        positions = torch.arange(start, end)
        scores = qsa_ops.indexer_scores(q_idx, comp_all)
        indices = qsa_ops.indexer_select(scores, positions, end, r, cfg.idx_budget)
        attn = qsa_ops.qsa_sparse_attention(q, k_all, v_all, indices)
        y = qsa_ops.qsa_output(attn, gate, w["o_proj"])
        if trace is not None:
            trace[f"{tag}.qsa.indices"] = indices
        return y, QSAState(k=k_all, v=v_all, raw_k=raw_all, comp_k=comp_all)

    def moe_block(self, x, w, trace=None, tag=""):
        cfg = self.cfg
        tw, tid, _ = moe_ops.moe_router(x, w["gate"], cfg.num_experts_per_tok, cfg.norm_topk_prob)
        routed = moe_ops.routed_experts(x, tw, tid, w["gate_up"], w["down"])
        shared = moe_ops.shared_expert(x, w["sh_gate"], w["sh_up"], w["sh_down"], w["sh_gate_w"])
        if trace is not None:
            trace[f"{tag}.moe.topk_ids"] = tid
            trace[f"{tag}.moe.topk_weights"] = tw
        return (routed.float() + shared.float()).to(x.dtype)

    def ple_block(self, streams, input_ids, w, st: PLEState | None):
        cfg = self.cfg
        ctx = (
            st.ngram_context
            if st is not None
            else torch.full((cfg.ngram_size - 1,), cfg.eos_token_id, dtype=torch.long)
        )
        ids = ple_ops.ple_ngram_ids(
            input_ids, ctx, w["multipliers"], w["sizes"], w["offsets"], cfg.eos_token_id,
            cfg.ngram_size, cfg.heads_per_ngram,
        )
        emb = ple_ops.ple_gather(ids, w["table"]).to(streams.dtype)
        key = torch.nn.functional.linear(emb, w["key"])
        value = torch.nn.functional.linear(emb, w["value"])
        gated, conv_in = ple_ops.ple_gate(
            key, value, streams, w["norm_key"], w["norm_query"], w["norm_conv"],
            cfg.rms_norm_eps, cfg.hc_count,
        )
        conv, conv_state = ple_ops.ple_short_conv(
            conv_in, w["conv"], st.conv if st else None, cfg.ple_conv_dilation
        )
        # nvidia/ops/ple.py:425-434: (gated + conv) rounded, then + outer residual.
        out = (streams.float() + (gated.float() + conv.float()).to(streams.dtype).float()).to(streams.dtype)
        new_ctx = torch.cat([ctx.long(), input_ids.long()])[-(cfg.ngram_size - 1) :]
        return out, PLEState(conv=conv_state, ngram_context=new_ctx), ids

    # ------------------------------------------------------------------ layer
    def layer_forward(self, idx, streams, input_ids, start, cos, sin, lstate, trace, gdn_mode):
        cfg, w = self.cfg, self.layers[idx]
        hc, eps = cfg.hc_count, cfg.rms_norm_eps
        tag = f"layers.{idx}"
        new: dict = {}
        if "ple" in w:
            streams, new["ple"], ids = self.ple_block(
                streams, input_ids, w["ple"], lstate.get("ple") if lstate is not None else None
            )
            if trace is not None:
                trace[f"{tag}.ple.ngram_ids"] = ids
                trace[f"{tag}.ple_out"] = streams.clone()
        a = w["attn_hc"]
        x, inj = hc_mix(streams, a["norm"], a["down"], a["up"], a["inject"], eps, hc)
        mixer_state = lstate.get("mixer") if lstate is not None else None
        if "gdn" in w:
            y, new["mixer"] = self.gdn_block(x, w["gdn"], mixer_state, gdn_mode)
        else:
            y, new["mixer"] = self.qsa_block(x, w["qsa"], mixer_state, start, cos, sin, trace, tag)
        if trace is not None:
            trace[f"{tag}.attn_in"] = x.clone()
            trace[f"{tag}.attn_out"] = y.clone()
            trace[f"{tag}.attn_inj"] = inj.clone()
        streams = hc_combine(streams, y, inj, hc)
        m = w["mlp_hc"]
        x, inj = hc_mix(streams, m["norm"], m["down"], m["up"], m["inject"], eps, hc)
        y = self.moe_block(x, w["moe"], trace, tag)
        streams = hc_combine(streams, y, inj, hc)
        if trace is not None:
            trace[f"{tag}.mlp_in"] = x.clone()
            trace[f"{tag}.mlp_out"] = y.clone()
            trace[f"{tag}.mlp_inj"] = inj.clone()
            trace[f"{tag}.out"] = streams.clone()
        return streams, new

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        state: ModelState | None = None,
        trace: dict | None = None,
        logits: str = "all",
        gdn_mode: str | None = None,
    ) -> dict:
        """Run ``input_ids`` [T].

        Returns {"logits": [T or 1, V] fp32 | None, "hidden": final multi-stream
        state [T, HC*H] (the MTP input), "sample": mixed stream [T, H]}.
        With ``trace`` (a dict) every layer's block inputs/outputs and stream
        state are recorded under ``layers.{i}.*``.
        """
        cfg = self.cfg
        input_ids = input_ids.reshape(-1).long()
        T = input_ids.numel()
        start = state.seq_len if state is not None else 0
        cos, sin = rope_cos_sin(torch.arange(start, start + T), cfg.rotary_dim, cfg.rope_theta)
        streams = embed(input_ids, self.embed_w, cfg.hc_count)
        if trace is not None:
            trace["embed"] = streams.clone()
        for idx in self.layer_ids:
            lstate = state.layers.get(idx, {}) if state is not None else None
            streams, new = self.layer_forward(
                idx, streams, input_ids, start, cos, sin, lstate, trace, gdn_mode
            )
            if state is not None:
                state.layers[idx] = new
        f = self.final_hc
        sample, _ = hc_mix(streams, f["norm"], f["down"], f["up"], None, cfg.rms_norm_eps, cfg.hc_count)
        if state is not None:
            state.seq_len = start + T
        out = {"hidden": streams, "sample": sample, "logits": None}
        if trace is not None:
            trace["final.sample"] = sample.clone()
        if logits != "none" and self.lm_head_w is not None:
            h = sample if logits == "all" else sample[-1:]
            out["logits"] = lm_head(h, self.lm_head_w)
        return out

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int,
        stop_ids: tuple[int, ...] = (),
        prefill_chunk: int | None = None,
        callback=None,
    ) -> list[int]:
        """Greedy decoding with explicit state (prefill, then one token per step)."""
        ids = torch.as_tensor(prompt_ids, dtype=torch.long).reshape(-1)
        state = self.new_state()
        chunk = prefill_chunk or ids.numel()
        for s in range(0, ids.numel(), chunk):
            out = self.forward(ids[s : s + chunk], state, logits="last")
        produced: list[int] = []
        for _ in range(max_new_tokens):
            nxt = int(out["logits"][-1].argmax())
            produced.append(nxt)
            if callback is not None:
                callback(nxt)
            if nxt in stop_ids:
                break
            out = self.forward(torch.tensor([nxt]), state, logits="last")
        return produced
