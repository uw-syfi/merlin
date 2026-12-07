"""MTP draft head (1 QSA decoder layer), reusing the target embedding and lm_head.

Fork: nvidia/mtp.py (Qwen4ExpMultiTokenPredictor.forward)::

    e       = fc_embedding(GemmaNorm_2560(embed(token_{t+1})))
    h       = fc_hidden(GemmaNorm_10240(hidden_t).view(HC, H))   # norm over all HC*H
    streams = hc_combine(h, e, injection=None)                   # unit weight, every stream
    streams = decoder_layer(streams)                             # QSA + MoE with HCs
    sample, multi = hyper_connection_mixer(streams)
    logits  = lm_head(sample)

``hidden_t`` is the target model's final multi-stream state (pre final mixer,
nvidia/model.py:584-589). Row alignment follows the proposer
(v1/spec_decode/llm_base_proposer.py:844-850): draft row ``t`` takes target
hidden ``t``, token ``t+1`` and position ``t``. Later draft steps feed the
MTP's own ``multi`` back as ``hidden`` at the next position. The MTP layer has
its own QSA KV / indexer caches (an independent ``ModelState``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import FlashNextReference, ModelState, _hc_weights, load_layer_weights
from .ops.head import lm_head
from .ops.hyperconnection import hc_combine, hc_mix
from .ops.norms import gemma_rms_norm
from .ops.rope import rope_cos_sin

MTP_LAYER_KEY = "mtp"


class MTPHead:
    def __init__(self, model: FlashNextReference):
        self.model = model
        cfg, ckpt, dt = model.cfg, model.ckpt, model.dtype
        self.fc_embedding = ckpt.get("mtp.fc_embedding.weight", dt)
        self.fc_hidden = ckpt.get("mtp.fc_hidden.weight", dt)
        self.norm_embedding = ckpt.get("mtp.pre_fc_norm_embedding.weight", dt)
        self.norm_hidden = ckpt.get("mtp.pre_fc_norm_hidden.weight", dt)
        # The MTP layer is a full-attention (QSA) layer (config mtp.layer_types).
        self.layer = load_layer_weights(ckpt, cfg, "mtp.layers.0", True, dt, with_ple=False)
        self.final_hc = _hc_weights(ckpt, "mtp.hyper_connection_mixer", dt, False)

    def prelude(self, hidden: torch.Tensor, next_ids: torch.Tensor) -> torch.Tensor:
        cfg, m = self.model.cfg, self.model
        T = hidden.shape[0]
        e = F.embedding(next_ids.long(), m.embed_w)
        e = F.linear(gemma_rms_norm(e, self.norm_embedding, cfg.rms_norm_eps), self.fc_embedding)
        h = gemma_rms_norm(hidden, self.norm_hidden, cfg.rms_norm_eps).view(T, cfg.hc_count, -1)
        h = F.linear(h, self.fc_hidden).flatten(-2)
        return hc_combine(h, e, None, cfg.hc_count)

    @torch.no_grad()
    def forward(
        self, hidden: torch.Tensor, next_ids: torch.Tensor, state: ModelState | None = None,
        trace: dict | None = None,
    ) -> dict:
        """hidden [T, HC*H] target multi-stream rows, next_ids [T] -> logits [T, V]."""
        m, cfg = self.model, self.model.cfg
        T = hidden.shape[0]
        start = state.seq_len if state is not None else 0
        cos, sin = rope_cos_sin(torch.arange(start, start + T), cfg.rotary_dim, cfg.rope_theta)
        streams = self.prelude(hidden, next_ids)
        if trace is not None:
            trace["mtp.prelude"] = streams.clone()
        w, eps, hc = self.layer, cfg.rms_norm_eps, cfg.hc_count
        st = state.layers.get(MTP_LAYER_KEY, {}).get("mixer") if state is not None else None
        a = w["attn_hc"]
        x, inj = hc_mix(streams, a["norm"], a["down"], a["up"], a["inject"], eps, hc)
        y, new_st = m.qsa_block(x, w["qsa"], st, start, cos, sin, trace, "mtp")
        streams = hc_combine(streams, y, inj, hc)
        b = w["mlp_hc"]
        x, inj = hc_mix(streams, b["norm"], b["down"], b["up"], b["inject"], eps, hc)
        streams = hc_combine(streams, m.moe_block(x, w["moe"], trace, "mtp"), inj, hc)
        f = self.final_hc
        sample, _ = hc_mix(streams, f["norm"], f["down"], f["up"], None, eps, hc)
        if state is not None:
            state.layers[MTP_LAYER_KEY] = {"mixer": new_st}
            state.seq_len = start + T
        return {"logits": lm_head(sample, m.lm_head_w), "hidden": streams, "sample": sample}
