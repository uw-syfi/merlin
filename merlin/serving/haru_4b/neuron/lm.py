"""Static-shape Trainium2 (Neuron) compiled LM + MeanFlow head for Haru-4B.

Key design choices:
- Haru-4B's 32 LM layers are 8 identical repeating blocks of ``[GDN, GDN, GDN, FullAttn]``.
  We compile ONE reusable ``HybridBlock4Step`` graph and execute it 8 times with per-block
  fused weights and state tensors, cutting compile time and NEFF HBM footprint by ~8x.
- Projections sharing an input are fused into single matmuls (GDN ``in_proj``,
  FullAttn ``qkv_proj``, MLP ``gate_up``).
- Zero-centered RMSNorm weights are pre-shifted to ``1 + w`` in FP32 at weight load time.
- Full-attention KV caches are mutated in-place via ``scatter_`` after attending over
  ``slots < pos`` plus the new key/value (avoiding read-after-write hazards and cache copies).
- GatedDeltaNet recurrent ``memory`` (FP32) and ``conv`` (BF16) are mutated in-place via ``copy_``.
- Supports arbitrary static batch size ``B`` and ``max_seq`` (default 4096) with per-row ``pos [B]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..config import HaruConfig
from .nki_attn import is_nki_attn_available, make_slots_q, run_nki_gqa_decode
from .nki_gdn import is_nki_gdn_available, run_nki_gdn_rec
from .runtime import compile_fn

BF16 = torch.bfloat16


def _rms_norm_fp32_gain(x: torch.Tensor, weight_fp32: torch.Tensor, eps: float) -> torch.Tensor:
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * weight_fp32).to(x.dtype)


def _gated_rms_norm(y: torch.Tensor, z: torch.Tensor, weight_fp32: torch.Tensor, eps: float) -> torch.Tensor:
    normed = F.rms_norm(y.float(), (y.shape[-1],), eps=eps) * weight_fp32
    return (normed * F.silu(z.float())).to(y.dtype)


def _rope_tables(rotary_dim: int, rope_theta: float, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(max_seq, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    return torch.cos(freqs), torch.sin(freqs)  # [max_seq, rotary_dim // 2] FP32


@dataclass
class GDNWeights:
    in_ln: torch.Tensor  # [H] FP32 (pre-shifted 1 + w)
    post_ln: torch.Tensor  # [H] FP32 (pre-shifted 1 + w)
    in_proj: torch.Tensor  # [conv_dim + value_dim + 2*Hv, H] BF16
    conv_w: torch.Tensor  # [conv_dim, 4] BF16
    neg_exp_a: torch.Tensor  # [Hv] FP32 (-exp(A_log))
    dt_bias: torch.Tensor  # [Hv] FP32
    norm_w: torch.Tensor  # [Dv] FP32
    out_proj: torch.Tensor  # [H, value_dim] BF16
    gate_up: torch.Tensor  # [2 * I, H] BF16
    down_proj: torch.Tensor  # [H, I] BF16

    def to(self, dev: torch.device) -> "GDNWeights":
        return GDNWeights(*(getattr(self, f.name).to(dev) for f in self.__dataclass_fields__.values()))

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.in_ln,
            self.post_ln,
            self.in_proj,
            self.conv_w,
            self.neg_exp_a,
            self.dt_bias,
            self.norm_w,
            self.out_proj,
            self.gate_up,
            self.down_proj,
        )


@dataclass
class FullAttnWeights:
    in_ln: torch.Tensor  # [H] FP32 (1 + w)
    post_ln: torch.Tensor  # [H] FP32 (1 + w)
    qkv_proj: torch.Tensor  # [2*Hq*D + 2*Hkv*D, H] BF16
    q_norm: torch.Tensor  # [D] FP32 (1 + w)
    k_norm: torch.Tensor  # [D] FP32 (1 + w)
    o_proj: torch.Tensor  # [H, Hq*D] BF16
    gate_up: torch.Tensor  # [2 * I, H] BF16
    down_proj: torch.Tensor  # [H, I] BF16

    def to(self, dev: torch.device) -> "FullAttnWeights":
        return FullAttnWeights(*(getattr(self, f.name).to(dev) for f in self.__dataclass_fields__.values()))

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (
            self.in_ln,
            self.post_ln,
            self.qkv_proj,
            self.q_norm,
            self.k_norm,
            self.o_proj,
            self.gate_up,
            self.down_proj,
        )


@dataclass
class Block4Weights:
    gdn: tuple[GDNWeights, GDNWeights, GDNWeights]
    attn: FullAttnWeights

    def to(self, dev: torch.device) -> "Block4Weights":
        return Block4Weights(
            gdn=(self.gdn[0].to(dev), self.gdn[1].to(dev), self.gdn[2].to(dev)),
            attn=self.attn.to(dev),
        )

    def as_flat_args(self) -> tuple[torch.Tensor, ...]:
        return (*self.gdn[0].as_tuple(), *self.gdn[1].as_tuple(), *self.gdn[2].as_tuple(), *self.attn.as_tuple())


@dataclass
class Block4State:
    conv: list[torch.Tensor]  # 3x [B, conv_dim, 3] BF16
    mem: list[torch.Tensor]  # 3x [B, Hv, Dv, Dk] FP32
    k_cache: torch.Tensor  # [B, Hkv, max_seq, D] BF16
    v_cache: torch.Tensor  # [B, Hkv, max_seq, D] BF16

    def zero_rows(self, rows: torch.Tensor | None = None) -> None:
        if rows is None:
            for c, m in zip(self.conv, self.mem):
                c.zero_()
                m.zero_()
            self.k_cache.zero_()
            self.v_cache.zero_()
        else:
            for c, m in zip(self.conv, self.mem):
                c[rows] = 0
                m[rows] = 0
            self.k_cache[rows] = 0
            self.v_cache[rows] = 0


def pack_lm_blocks_from_state(
    cfg: HaruConfig, state: dict[str, torch.Tensor], tp_rank: int = 0, tp_size: int = 1
) -> list[Block4Weights]:
    """Pack checkpoint tensors into 8 repeating ``Block4Weights`` (optionally TP-sharded)."""
    lm = cfg.lm
    n_blocks = lm.num_hidden_layers // 4
    assert lm.num_hidden_layers == n_blocks * 4
    assert lm.linear_num_key_heads % tp_size == 0
    assert lm.linear_num_value_heads % tp_size == 0
    assert lm.num_attention_heads % tp_size == 0
    assert lm.num_key_value_heads % tp_size == 0
    assert lm.intermediate_size % tp_size == 0

    def _shard_rows(w: torch.Tensor) -> torch.Tensor:
        if tp_size == 1:
            return w
        return w.chunk(tp_size, dim=0)[tp_rank].contiguous()

    def _shard_cols(w: torch.Tensor) -> torch.Tensor:
        if tp_size == 1:
            return w
        return w.chunk(tp_size, dim=1)[tp_rank].contiguous()

    blocks: list[Block4Weights] = []
    for bi in range(n_blocks):
        gdns: list[GDNWeights] = []
        for sub in range(3):
            li = bi * 4 + sub
            p = f"lm.layers.{li}"
            assert lm.layer_types[li] == "linear_attention"

            qkv_w = state[f"{p}.linear_attn.in_proj_qkv.weight"].to(BF16)
            wq, wk, wv = qkv_w.split([lm.linear_key_dim, lm.linear_key_dim, lm.linear_value_dim], dim=0)
            qkv_sh = torch.cat([_shard_rows(wq), _shard_rows(wk), _shard_rows(wv)], dim=0)
            z_sh = _shard_rows(state[f"{p}.linear_attn.in_proj_z.weight"].to(BF16))
            b_sh = _shard_rows(state[f"{p}.linear_attn.in_proj_b.weight"].to(BF16))
            a_sh = _shard_rows(state[f"{p}.linear_attn.in_proj_a.weight"].to(BF16))
            in_proj = torch.cat([qkv_sh, z_sh, b_sh, a_sh], dim=0).contiguous()

            cw = state[f"{p}.linear_attn.conv1d.weight"].squeeze(1).to(BF16)  # [conv_dim, 4]
            cw_q, cw_k, cw_v = cw.split([lm.linear_key_dim, lm.linear_key_dim, lm.linear_value_dim], dim=0)
            conv_w = torch.cat([_shard_rows(cw_q), _shard_rows(cw_k), _shard_rows(cw_v)], dim=0).contiguous()

            neg_exp_a = (-torch.exp(_shard_rows(state[f"{p}.linear_attn.A_log"].float()))).contiguous()
            dt_bias = _shard_rows(state[f"{p}.linear_attn.dt_bias"].float()).contiguous()
            norm_w = state[f"{p}.linear_attn.norm.weight"].float().contiguous()
            out_proj = _shard_cols(state[f"{p}.linear_attn.out_proj.weight"].to(BF16))

            wg = _shard_rows(state[f"{p}.mlp.gate_proj.weight"].to(BF16))
            wu = _shard_rows(state[f"{p}.mlp.up_proj.weight"].to(BF16))
            gate_up = torch.cat([wg, wu], dim=0).contiguous()
            down_proj = _shard_cols(state[f"{p}.mlp.down_proj.weight"].to(BF16))

            gdns.append(
                GDNWeights(
                    in_ln=(1.0 + state[f"{p}.input_layernorm.weight"].float()).contiguous(),
                    post_ln=(1.0 + state[f"{p}.post_attention_layernorm.weight"].float()).contiguous(),
                    in_proj=in_proj,
                    conv_w=conv_w,
                    neg_exp_a=neg_exp_a,
                    dt_bias=dt_bias,
                    norm_w=norm_w,
                    out_proj=out_proj,
                    gate_up=gate_up,
                    down_proj=down_proj,
                )
            )

        li = bi * 4 + 3
        p = f"lm.layers.{li}"
        assert lm.layer_types[li] == "full_attention"
        wq = _shard_rows(state[f"{p}.self_attn.q_proj.weight"].to(BF16))
        wk = _shard_rows(state[f"{p}.self_attn.k_proj.weight"].to(BF16))
        wv = _shard_rows(state[f"{p}.self_attn.v_proj.weight"].to(BF16))
        qkv_proj = torch.cat([wq, wk, wv], dim=0).contiguous()
        o_proj = _shard_cols(state[f"{p}.self_attn.o_proj.weight"].to(BF16))

        wg = _shard_rows(state[f"{p}.mlp.gate_proj.weight"].to(BF16))
        wu = _shard_rows(state[f"{p}.mlp.up_proj.weight"].to(BF16))
        gate_up = torch.cat([wg, wu], dim=0).contiguous()
        down_proj = _shard_cols(state[f"{p}.mlp.down_proj.weight"].to(BF16))

        attn = FullAttnWeights(
            in_ln=(1.0 + state[f"{p}.input_layernorm.weight"].float()).contiguous(),
            post_ln=(1.0 + state[f"{p}.post_attention_layernorm.weight"].float()).contiguous(),
            qkv_proj=qkv_proj,
            q_norm=(1.0 + state[f"{p}.self_attn.q_norm.weight"].float()).contiguous(),
            k_norm=(1.0 + state[f"{p}.self_attn.k_norm.weight"].float()).contiguous(),
            o_proj=o_proj,
            gate_up=gate_up,
            down_proj=down_proj,
        )
        blocks.append(Block4Weights(gdn=(gdns[0], gdns[1], gdns[2]), attn=attn))
    return blocks


class HybridBlock4Step(nn.Module):
    """Single-token (T=1) step of one 4-layer hybrid block (3x GatedDeltaNet + 1x FullAttention).

    All weights and per-block caches are passed as arguments so one compiled NEFF serves
    all 8 blocks of Haru-4B.
    """

    def __init__(self, cfg: HaruConfig, max_seq: int = 4096, tp_size: int = 1):
        super().__init__()
        lm = cfg.lm
        self.eps = lm.rms_norm_eps
        self.max_seq = max_seq
        self.tp_size = tp_size

        self.hk = lm.linear_num_key_heads // tp_size
        self.hv = lm.linear_num_value_heads // tp_size
        self.dk = lm.linear_key_head_dim
        self.dv = lm.linear_value_head_dim
        self.gdn_rep = self.hv // self.hk
        self.key_dim = self.hk * self.dk
        self.val_dim = self.hv * self.dv
        self.conv_dim = 2 * self.key_dim + self.val_dim
        self.q_scale = self.dk**-0.5

        self.nh = lm.num_attention_heads // tp_size
        self.nkv = lm.num_key_value_heads // tp_size
        self.hd = lm.head_dim
        self.attn_rep = self.nh // self.nkv
        self.rotary_dim = lm.rotary_dim
        self.attn_scale = self.hd**-0.5

        self.inter = lm.intermediate_size // tp_size

        cos, sin = _rope_tables(self.rotary_dim, lm.rope_theta, max_seq)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("slots", torch.arange(max_seq, dtype=torch.long), persistent=False)
        if max_seq == 4096:
            self.register_buffer("slots_q", make_slots_q(max_seq), persistent=False)

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1:
            import torch.distributed as dist

            return dist.nn.functional.all_reduce(x)
        return x

    def gdn_pre(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        conv_state: torch.Tensor,
        in_ln: torch.Tensor,
        in_proj: torch.Tensor,
        conv_w: torch.Tensor,
        neg_exp_a: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = _rms_norm_fp32_gain(x, in_ln, self.eps)  # [B, H]
        proj = F.linear(h, in_proj)
        qkv, z, b_in, a_in = proj.split([self.conv_dim, self.val_dim, self.hv, self.hv], dim=-1)

        # Causal depthwise conv1d at T=1: dot with 4 taps [conv_state (3), qkv (1)]
        conv_in = torch.cat([conv_state, qkv.unsqueeze(-1)], dim=-1)  # [B, conv_dim, 4]
        conv_new = torch.where(active_mask[:, None, None], conv_in[..., 1:], conv_state)
        conv_state.copy_(conv_new)
        mixed = F.silu((conv_in * conv_w.unsqueeze(0)).sum(dim=-1))  # [B, conv_dim]

        q, k, v = mixed.split([self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.reshape(b, self.hk, self.dk).float()
        k = k.reshape(b, self.hk, self.dk).float()
        v = v.reshape(b, self.hv, self.dv).float()

        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * self.q_scale
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

        if self.gdn_rep > 1:
            q = q.repeat_interleave(self.gdn_rep, dim=1)  # [B, Hv, Dk]
            k = k.repeat_interleave(self.gdn_rep, dim=1)  # [B, Hv, Dk]

        beta = torch.sigmoid(b_in.float())  # [B, Hv]
        decay = torch.exp(neg_exp_a * F.softplus(a_in.float() + dt_bias))  # [B, Hv]
        return q, k, v, decay, beta, z

    def gdn_rec(
        self,
        mem_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        s = mem_state * decay[:, :, None, None]  # [B, Hv, Dv, Dk] FP32
        kv_mem = (s * k[:, :, None, :]).sum(dim=-1)  # [B, Hv, Dv] FP32 VectorE mul-reduce
        delta = (v - kv_mem) * beta[:, :, None]  # [B, Hv, Dv]
        s = s + delta.unsqueeze(-1) * k.unsqueeze(-2)
        mem_new = torch.where(active_mask[:, None, None, None], s, mem_state)
        mem_state.copy_(mem_new)
        return (s * q[:, :, None, :]).sum(dim=-1).to(BF16)  # [B, Hv, Dv]

    def gdn_post(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        norm_w: torch.Tensor,
        out_proj: torch.Tensor,
        post_ln: torch.Tensor,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        b = x.shape[0]
        y = _gated_rms_norm(y, z.reshape(b, self.hv, self.dv), norm_w, self.eps)
        r = self._all_reduce(F.linear(y.reshape(b, self.val_dim), out_proj))
        x = x + r

        m_in = _rms_norm_fp32_gain(x, post_ln, self.eps)
        g_up = F.linear(m_in, gate_up)
        gate, up = g_up.split(self.inter, dim=-1)
        m_out = self._all_reduce(F.linear(F.silu(gate) * up, down_proj))
        return x + m_out

    def gdn_pre_nki(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        conv_state: torch.Tensor,
        in_ln: torch.Tensor,
        in_proj: torch.Tensor,
        conv_w: torch.Tensor,
        neg_exp_a: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = _rms_norm_fp32_gain(x, in_ln, self.eps)
        proj = F.linear(h, in_proj)
        qkv, z, b_in, a_in = proj.split([self.conv_dim, self.val_dim, self.hv, self.hv], dim=-1)

        conv_in = torch.cat([conv_state, qkv.unsqueeze(-1)], dim=-1)
        conv_new = torch.where(active_mask[:, None, None], conv_in[..., 1:], conv_state)
        conv_state.copy_(conv_new)
        mixed = F.silu((conv_in * conv_w.unsqueeze(0)).sum(dim=-1))

        q, k, v = mixed.split([self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q_k = q.reshape(b, self.hk, self.dk).float()
        k_k = k.reshape(b, self.hk, self.dk).float()
        v = v.reshape(b, self.hv, self.dv).float()

        q_k = q_k * torch.rsqrt((q_k * q_k).sum(dim=-1, keepdim=True) + 1e-6) * self.q_scale
        k_k = k_k * torch.rsqrt((k_k * k_k).sum(dim=-1, keepdim=True) + 1e-6)

        beta_eff = torch.where(active_mask[:, None], torch.sigmoid(b_in.float()), 0.0)
        dec_eff = torch.where(active_mask[:, None], torch.exp(neg_exp_a * F.softplus(a_in.float() + dt_bias)), 1.0)

        dot_k = (k_k * q_k).sum(dim=-1)  # [B, Hk]
        if self.gdn_rep > 1:
            q_rep = q_k.repeat_interleave(self.gdn_rep, dim=1)
            k_rep = k_k.repeat_interleave(self.gdn_rep, dim=1)
            dot = dot_k.repeat_interleave(self.gdn_rep, dim=1)[:, :, None]
        else:
            q_rep, k_rep, dot = q_k, k_k, dot_k[:, :, None]

        m_u = -(beta_eff * dec_eff)[:, :, None] * k_rep
        m_o = dec_eff[:, :, None] * q_rep + dot * m_u
        w_u = beta_eff[:, :, None] * v
        w_o = dot * w_u

        hk_nc = self.hk // 2
        hv_nc = self.hv // 2
        k_nki = k_k.reshape(b, 2, hk_nc, self.dk).permute(1, 3, 0, 2).contiguous()
        mv_nki = torch.stack([m_u, m_o], dim=-1).reshape(b, 2, hv_nc, self.dk, 2).permute(1, 3, 0, 2, 4).contiguous()
        wv_nki = torch.stack([w_u, w_o], dim=-1).reshape(b, 2, hv_nc, self.dv, 2).permute(1, 3, 0, 2, 4).contiguous()
        dec_nki = dec_eff.reshape(b, 2, hv_nc).permute(1, 0, 2)[:, None, :, :].expand(2, self.dk, b, hv_nc).contiguous()
        return k_nki, mv_nki, wv_nki, dec_nki, z

    def gdn_rec_nki(
        self,
        mem_state: torch.Tensor,
        k_nki: torch.Tensor,
        mv_nki: torch.Tensor,
        wv_nki: torch.Tensor,
        dec_nki: torch.Tensor,
    ) -> torch.Tensor:
        y_nki, mem_new = run_nki_gdn_rec(mem_state, k_nki, mv_nki, wv_nki, dec_nki)
        mem_state.copy_(mem_new)
        return y_nki

    def gdn_post_nki(
        self,
        x: torch.Tensor,
        y_nki: torch.Tensor,
        z: torch.Tensor,
        norm_w: torch.Tensor,
        out_proj: torch.Tensor,
        post_ln: torch.Tensor,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        b = x.shape[0]
        y = y_nki.permute(2, 0, 3, 1).reshape(b, self.hv, self.dv)
        return self.gdn_post(x, y, z, norm_w, out_proj, post_ln, gate_up, down_proj)

    def attn_pre_nki(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        in_ln: torch.Tensor,
        qkv_proj: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = _rms_norm_fp32_gain(x, in_ln, self.eps)
        qkv = F.linear(h, qkv_proj)
        q_dim = 2 * self.nh * self.hd
        kv_dim = self.nkv * self.hd
        q_gate, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

        q, gate = q_gate.reshape(b, self.nh, 2 * self.hd).split(self.hd, dim=-1)
        q = _rms_norm_fp32_gain(q, q_norm, self.eps)
        k = _rms_norm_fp32_gain(k.reshape(b, self.nkv, self.hd), k_norm, self.eps)
        v = v.reshape(b, self.nkv, self.hd)

        cos = self.rope_cos.index_select(0, pos)[:, None, :]
        sin = self.rope_sin.index_select(0, pos)[:, None, :]
        half = self.rotary_dim // 2

        q_rot = q[..., : self.rotary_dim].float()
        q1, q2 = q_rot[..., :half], q_rot[..., half:]
        q = torch.cat(
            [torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(x.dtype), q[..., self.rotary_dim :]],
            dim=-1,
        )

        k_rot = k[..., : self.rotary_dim].float()
        k1, k2 = k_rot[..., :half], k_rot[..., half:]
        k = torch.cat(
            [torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(x.dtype), k[..., self.rotary_dim :]],
            dim=-1,
        )

        # Write new (k, v) into NKI-layout caches at slot pos[b] before NKI attention reads slot <= pos[b].
        k_ins = k.reshape(b, self.nkv, 2, 128).permute(0, 1, 3, 2).unsqueeze(-1)  # [B, nkv, 128, 2, 1]
        k_idx = pos.view(b, 1, 1, 1, 1).expand(b, self.nkv, 128, 2, 1)
        k_cache.view(b, self.nkv, 128, 2, self.max_seq).scatter_(-1, k_idx, k_ins)

        n_tiles = self.max_seq // 128
        pos_v = (pos % 128) * n_tiles + (pos // 128)
        v_idx = pos_v.view(b, 1, 1, 1).expand(b, self.nkv, 1, self.hd)
        v_cache.view(b, self.nkv, self.max_seq, self.hd).scatter_(2, v_idx, v.unsqueeze(2))

        q_nki = (
            (q.float() * self.attn_scale)
            .to(BF16)
            .reshape(b, 2, self.nkv // 2, self.attn_rep, 2, 128)
            .permute(1, 5, 0, 2, 4, 3)
            .contiguous()
        )
        pos_nki = pos.float()[None, :].expand(128, b).contiguous()
        return q_nki, pos_nki, gate

    def attn_kv_nki(
        self,
        q_nki: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_nki: torch.Tensor,
    ) -> torch.Tensor:
        return run_nki_gqa_decode(q_nki, k_cache, v_cache, pos_nki, self.slots_q)

    def attn_post_nki(
        self,
        x: torch.Tensor,
        o_nki: torch.Tensor,
        gate: torch.Tensor,
        o_proj: torch.Tensor,
        post_ln: torch.Tensor,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        b = x.shape[0]
        out_flat = o_nki.reshape(b, self.nh * self.hd)
        gate_flat = gate.reshape(b, self.nh * self.hd)
        r = self._all_reduce(F.linear(out_flat * torch.sigmoid(gate_flat.float()).to(x.dtype), o_proj))
        x = x + r

        m_in = _rms_norm_fp32_gain(x, post_ln, self.eps)
        g_up = F.linear(m_in, gate_up)
        m_gate, m_up = g_up.split(self.inter, dim=-1)
        m_out = self._all_reduce(F.linear(F.silu(m_gate) * m_up, down_proj))
        return x + m_out

    def _run_gdn_layer(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        conv_state: torch.Tensor,
        mem_state: torch.Tensor,
        in_ln: torch.Tensor,
        post_ln: torch.Tensor,
        in_proj: torch.Tensor,
        conv_w: torch.Tensor,
        neg_exp_a: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        out_proj: torch.Tensor,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        q, k, v, decay, beta, z = self.gdn_pre(x, active_mask, conv_state, in_ln, in_proj, conv_w, neg_exp_a, dt_bias)
        y = self.gdn_rec(mem_state, q, k, v, decay, beta, active_mask)
        return self.gdn_post(x, y, z, norm_w, out_proj, post_ln, gate_up, down_proj)

    def _run_attn_layer(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        in_ln: torch.Tensor,
        post_ln: torch.Tensor,
        qkv_proj: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        o_proj: torch.Tensor,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        b = x.shape[0]
        h = _rms_norm_fp32_gain(x, in_ln, self.eps)
        qkv = F.linear(h, qkv_proj)
        q_dim = 2 * self.nh * self.hd
        kv_dim = self.nkv * self.hd
        q_gate, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

        q, gate = q_gate.reshape(b, self.nh, 2 * self.hd).split(self.hd, dim=-1)
        q = _rms_norm_fp32_gain(q, q_norm, self.eps)  # [B, nh, hd]
        k = _rms_norm_fp32_gain(k.reshape(b, self.nkv, self.hd), k_norm, self.eps)  # [B, nkv, hd]
        v = v.reshape(b, self.nkv, self.hd)

        # Partial RoPE on first rotary_dim (64) dims
        cos = self.rope_cos.index_select(0, pos)[:, None, :]  # [B, 1, 32] FP32
        sin = self.rope_sin.index_select(0, pos)[:, None, :]
        half = self.rotary_dim // 2

        q_rot = q[..., : self.rotary_dim].float()
        q1, q2 = q_rot[..., :half], q_rot[..., half:]
        q = torch.cat([torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(x.dtype), q[..., self.rotary_dim :]], dim=-1)

        k_rot = k[..., : self.rotary_dim].float()
        k1, k2 = k_rot[..., :half], k_rot[..., half:]
        k = torch.cat([torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(x.dtype), k[..., self.rotary_dim :]], dim=-1)

        # Attend over old BF16 cache (< pos) + new (k, v) using BF16-in / FP32-accum matmuls
        # and FP32 softmax (avoids materializing FP32 copies of the full KV cache).
        qg_bf = q.reshape(b, self.nkv, self.attn_rep, self.hd)
        neg = torch.finfo(torch.float32).min
        bias = torch.where(self.slots[None, :] < pos[:, None], 0.0, neg)[:, None, None, :]  # [B, 1, 1, S]
        s_old = torch.matmul(qg_bf, k_cache.transpose(2, 3)).float() * self.attn_scale + bias  # [B, nkv, rep, S]
        s_new = (qg_bf.float() * k.float()[:, :, None, :]).sum(dim=-1, keepdim=True) * self.attn_scale  # [B, nkv, rep, 1]
        p = torch.softmax(torch.cat([s_old, s_new], dim=-1), dim=-1)
        out = (
            torch.matmul(p[..., : self.max_seq].to(x.dtype), v_cache).float()
            + p[..., self.max_seq :] * v.float()[:, :, None, :]
        )

        # Write new k, v into cache in-place after reading old cache
        idx = pos.view(b, 1, 1, 1).expand(b, self.nkv, 1, self.hd)
        k_cache.scatter_(2, idx, k.unsqueeze(2))
        v_cache.scatter_(2, idx, v.unsqueeze(2))

        out_flat = out.reshape(b, self.nh * self.hd).to(x.dtype)
        gate_flat = gate.reshape(b, self.nh * self.hd)
        r = self._all_reduce(F.linear(out_flat * torch.sigmoid(gate_flat.float()).to(x.dtype), o_proj))
        x = x + r

        m_in = _rms_norm_fp32_gain(x, post_ln, self.eps)
        g_up = F.linear(m_in, gate_up)
        m_gate, m_up = g_up.split(self.inter, dim=-1)
        m_out = self._all_reduce(F.linear(F.silu(m_gate) * m_up, down_proj))
        return x + m_out

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        active_mask: torch.Tensor,
        conv0: torch.Tensor,
        mem0: torch.Tensor,
        conv1: torch.Tensor,
        mem1: torch.Tensor,
        conv2: torch.Tensor,
        mem2: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *weights: torch.Tensor,
    ) -> torch.Tensor:
        w0 = weights[0:10]
        w1 = weights[10:20]
        w2 = weights[20:30]
        wa = weights[30:38]
        x = self._run_gdn_layer(x, active_mask, conv0, mem0, *w0)
        x = self._run_gdn_layer(x, active_mask, conv1, mem1, *w1)
        x = self._run_gdn_layer(x, active_mask, conv2, mem2, *w2)
        x = self._run_attn_layer(x, pos, k_cache, v_cache, *wa)
        return x


class EmbedAndOutputStep(nn.Module):
    """Compiled input embedding (text + model/user audio projectors) and output (norm + logits + MeanFlow)."""

    def __init__(self, cfg: HaruConfig, state: dict[str, torch.Tensor]):
        super().__init__()
        lm = cfg.lm
        hc = cfg.head
        self.eps = lm.rms_norm_eps
        self.head_eps = hc.norm_eps
        self.interval_embed = hc.interval_embed
        self.pad_id = cfg.pad_token_id
        self.eop_id = cfg.eop_token_id

        self.embed_w = nn.Parameter(state["lm.embed_tokens.weight"].to(BF16), requires_grad=False)
        self.final_ln = nn.Parameter((1.0 + state["lm.norm.weight"].float()), requires_grad=False)

        # Audio projectors
        self.m_fc1_w = nn.Parameter(state["model_audio_proj.fc1.weight"].to(BF16), requires_grad=False)
        self.m_fc1_b = nn.Parameter(state["model_audio_proj.fc1.bias"].to(BF16), requires_grad=False)
        self.m_norm_w = nn.Parameter(state["model_audio_proj.norm.weight"].float(), requires_grad=False)
        self.m_fc2_w = nn.Parameter(state["model_audio_proj.fc2.weight"].to(BF16), requires_grad=False)
        self.m_fc2_b = nn.Parameter(state["model_audio_proj.fc2.bias"].to(BF16), requires_grad=False)

        self.u_fc1_w = nn.Parameter(state["user_audio_proj.fc1.weight"].to(BF16), requires_grad=False)
        self.u_fc1_b = nn.Parameter(state["user_audio_proj.fc1.bias"].to(BF16), requires_grad=False)
        self.u_norm_w = nn.Parameter(state["user_audio_proj.norm.weight"].float(), requires_grad=False)
        self.u_fc2_w = nn.Parameter(state["user_audio_proj.fc2.weight"].to(BF16), requires_grad=False)
        self.u_fc2_b = nn.Parameter(state["user_audio_proj.fc2.bias"].to(BF16), requires_grad=False)

        self.register_buffer("latent_scale", state["latent_scale"].float().reshape(()), persistent=False)
        self.register_buffer("latent_bias", state["latent_bias"].float().reshape(()), persistent=False)
        stream_w = state["lm.embed_tokens.weight"][[self.pad_id, self.eop_id]].float()
        self.register_buffer("stream_embed_fp32", stream_w, persistent=False)

        # MeanFlow Head weights
        self.h_latent_proj = nn.Parameter(state["head.latent_proj.weight"].to(BF16), requires_grad=False)
        self.h_cond_proj = nn.Parameter(state["head.cond_proj.weight"].to(BF16), requires_grad=False)
        for name in ("t_embed", "dt_embed", "h_embed", "omega_embed"):
            setattr(self, f"h_{name}_fc1", nn.Parameter(state[f"head.{name}.fc1.weight"].to(BF16), requires_grad=False))
            setattr(self, f"h_{name}_fc2", nn.Parameter(state[f"head.{name}.fc2.weight"].to(BF16), requires_grad=False))

        self.num_head_layers = hc.num_layers
        for i in range(hc.num_layers):
            setattr(self, f"hl{i}_norm", nn.Parameter(state[f"head.layers.{i}.norm.weight"].to(BF16), requires_grad=False))
            setattr(self, f"hl{i}_ada", nn.Parameter(state[f"head.layers.{i}.ada.weight"].to(BF16), requires_grad=False))
            setattr(self, f"hl{i}_gate", nn.Parameter(state[f"head.layers.{i}.ffn.gate_proj.weight"].to(BF16), requires_grad=False))
            setattr(self, f"hl{i}_up", nn.Parameter(state[f"head.layers.{i}.ffn.up_proj.weight"].to(BF16), requires_grad=False))
            setattr(self, f"hl{i}_down", nn.Parameter(state[f"head.layers.{i}.ffn.down_proj.weight"].to(BF16), requires_grad=False))

        self.hf_ada = nn.Parameter(state["head.final.ada.weight"].to(BF16), requires_grad=False)
        self.hf_proj = nn.Parameter(state["head.final.proj.weight"].to(BF16), requires_grad=False)

        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("mf_freqs", freqs, persistent=False)

    def _scalar_embed(self, val: torch.Tensor, fc1: torch.Tensor, fc2: torch.Tensor) -> torch.Tensor:
        args = val.float()[:, None] * self.mf_freqs
        feats = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(BF16)
        return F.linear(F.silu(F.linear(feats, fc1)), fc2)

    def embed_step(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor,
        user_latents: torch.Tensor,
        model_mask: torch.Tensor,
        user_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``tokens [B]``, raw latents ``[B, 64]`` FP32, masks ``[B]`` BF16 -> ``[B, H]`` BF16."""
        x = F.embedding(tokens, self.embed_w)
        ms = ((model_latents.float() + self.latent_bias) * self.latent_scale).to(BF16)
        ym = F.linear(ms, self.m_fc1_w, self.m_fc1_b)
        ym = (F.rms_norm(ym.float(), (ym.shape[-1],), eps=1e-6) * self.m_norm_w).to(BF16)
        ym = F.linear(ym, self.m_fc2_w, self.m_fc2_b) * model_mask[:, None]

        us = ((user_latents.float() + self.latent_bias) * self.latent_scale).to(BF16)
        yu = F.linear(us, self.u_fc1_w, self.u_fc1_b)
        yu = (F.rms_norm(yu.float(), (yu.shape[-1],), eps=1e-6) * self.u_norm_w).to(BF16)
        yu = F.linear(yu, self.u_fc2_w, self.u_fc2_b) * user_mask[:, None]
        return x + ym + yu

    def output_step(
        self,
        hidden_pre_norm: torch.Tensor,
        noise: torch.Tensor,
        guidance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Final norm + text logits + FP32 PAD/EOP logits + 1-step MeanFlow audio latent.

        Returns ``(hidden [B, H] BF16, logits [B, V] FP32, stream_logits [B, 2] FP32, raw_latent [B, 64] FP32)``.
        """
        b = hidden_pre_norm.shape[0]
        h = _rms_norm_fp32_gain(hidden_pre_norm, self.final_ln, self.eps)
        logits = F.linear(h, self.embed_w).float()
        stream_logits = torch.matmul(h.float(), self.stream_embed_fp32.T)

        # 1-step MeanFlow head (t=0, h=1)
        cond = F.linear(h, self.h_cond_proj)
        zeros = torch.zeros((b,), device=h.device, dtype=torch.float32)
        ones = torch.ones((b,), device=h.device, dtype=torch.float32)
        dt_val = torch.full((b,), self.interval_embed, device=h.device, dtype=torch.float32)
        omega = 1.0 - 1.0 / guidance.float()

        c = cond
        c = c + self._scalar_embed(zeros, self.h_t_embed_fc1, self.h_t_embed_fc2)
        c = c + self._scalar_embed(dt_val, self.h_dt_embed_fc1, self.h_dt_embed_fc2)
        c = c + self._scalar_embed(ones, self.h_h_embed_fc1, self.h_h_embed_fc2)
        c = c + self._scalar_embed(omega, self.h_omega_embed_fc1, self.h_omega_embed_fc2)
        c = F.silu(c)

        z = noise.to(BF16)
        x = F.linear(z, self.h_latent_proj)
        for i in range(self.num_head_layers):
            shift, scale, gate = F.linear(c, getattr(self, f"hl{i}_ada")).chunk(3, dim=-1)
            hn = F.rms_norm(x.float(), (x.shape[-1],), eps=self.head_eps).to(BF16) * getattr(self, f"hl{i}_norm")
            ffn_in = hn * (1 + scale) + shift
            ffn_out = F.linear(
                F.silu(F.linear(ffn_in, getattr(self, f"hl{i}_gate"))) * F.linear(ffn_in, getattr(self, f"hl{i}_up")),
                getattr(self, f"hl{i}_down"),
            )
            x = x + gate * ffn_out

        shift, scale = F.linear(c, self.hf_ada).chunk(2, dim=-1)
        vel = F.linear(F.rms_norm(x.float(), (x.shape[-1],), eps=self.head_eps).to(BF16) * (1 + scale) + shift, self.hf_proj)
        norm_latent = z + vel
        raw_latent = norm_latent.float() / self.latent_scale - self.latent_bias
        return h, logits, stream_logits, raw_latent


class NeuronHaruLM:
    """Compiled Trainium2 Haru-4B LM + MeanFlow Head runner for static batch size ``B``."""

    def __init__(
        self,
        cfg: HaruConfig,
        state: dict[str, torch.Tensor],
        dev: torch.device,
        batch_size: int = 1,
        max_seq: int = 4096,
        tp_rank: int = 0,
        tp_size: int = 1,
        compile_graphs: bool = True,
        use_nki: bool = True,
    ):
        self.cfg = cfg
        self.dev = dev
        self.batch_size = batch_size
        self.max_seq = max_seq
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        self.blocks = [b.to(dev) for b in pack_lm_blocks_from_state(cfg, state, tp_rank=tp_rank, tp_size=tp_size)]
        self.block_flat_weights = [b.as_flat_args() for b in self.blocks]

        self.block_mod = HybridBlock4Step(cfg, max_seq=max_seq, tp_size=tp_size).to(dev).eval()
        self.io_mod = EmbedAndOutputStep(cfg, state).to(dev).eval()

        self.use_nki = bool(
            use_nki
            and compile_graphs
            and dev.type == "neuron"
            and tp_size == 1
            and max_seq == 4096
            and is_nki_gdn_available()
            and is_nki_attn_available()
        )

        if self.use_nki:
            self.gdn_pre_fn = compile_fn(self.block_mod.gdn_pre_nki)
            self.gdn_rec_fn = compile_fn(self.block_mod.gdn_rec_nki)
            self.gdn_post_fn = compile_fn(self.block_mod.gdn_post_nki)
            self.attn_pre_fn = compile_fn(self.block_mod.attn_pre_nki)
            self.attn_kv_fn = compile_fn(self.block_mod.attn_kv_nki)
            self.attn_post_fn = compile_fn(self.block_mod.attn_post_nki)
            self.embed_step = compile_fn(self.io_mod.embed_step)
            self.output_step = compile_fn(self.io_mod.output_step)
        elif compile_graphs and dev.type == "neuron":
            # Compile GDN recurrence separately from projections/MLP to prevent SBUF spilling at B >= 4.
            self.gdn_pre_fn = compile_fn(self.block_mod.gdn_pre)
            self.gdn_rec_fn = compile_fn(self.block_mod.gdn_rec)
            self.gdn_post_fn = compile_fn(self.block_mod.gdn_post)
            self.attn_layer_fn = compile_fn(self.block_mod._run_attn_layer)
            self.embed_step = compile_fn(self.io_mod.embed_step)
            self.output_step = compile_fn(self.io_mod.output_step)
        else:
            self.gdn_pre_fn = self.block_mod.gdn_pre
            self.gdn_rec_fn = self.block_mod.gdn_rec
            self.gdn_post_fn = self.block_mod.gdn_post
            self.attn_layer_fn = self.block_mod._run_attn_layer
            self.embed_step = self.io_mod.embed_step
            self.output_step = self.io_mod.output_step

        self.register_all_active = torch.ones(batch_size, dtype=torch.bool).to(dev)

    def allocate_states(self, batch_size: int | None = None) -> list[Block4State]:
        b = batch_size or self.batch_size
        bm = self.block_mod
        states: list[Block4State] = []
        for _ in range(len(self.blocks)):
            conv = [torch.zeros(b, bm.conv_dim, 3, device=self.dev, dtype=BF16) for _ in range(3)]
            if self.use_nki:
                mem = [
                    torch.zeros(b, 2, bm.dk, (bm.hv // 2) * bm.dv, device=self.dev, dtype=torch.float32)
                    for _ in range(3)
                ]
                k_cache = torch.zeros(b, 2, bm.nkv // 2, 128, 2 * self.max_seq, device=self.dev, dtype=BF16)
                v_cache = torch.zeros(
                    b, 2, bm.nkv // 2, 128, (self.max_seq // 128) * bm.hd, device=self.dev, dtype=BF16
                )
            else:
                mem = [torch.zeros(b, bm.hv, bm.dv, bm.dk, device=self.dev, dtype=torch.float32) for _ in range(3)]
                k_cache = torch.zeros(b, bm.nkv, self.max_seq, bm.hd, device=self.dev, dtype=BF16)
                v_cache = torch.zeros(b, bm.nkv, self.max_seq, bm.hd, device=self.dev, dtype=BF16)
            states.append(Block4State(conv=conv, mem=mem, k_cache=k_cache, v_cache=v_cache))
        return states

    def _run_backbone(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        states: list[Block4State],
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        from .runtime import wait

        h = x
        if self.use_nki:
            for bi, (blk, st) in enumerate(zip(self.blocks, states, strict=True)):
                for sub in range(3):
                    gw = blk.gdn[sub]
                    k_nki, mv_nki, wv_nki, dec_nki, z = self.gdn_pre_fn(
                        h, active_mask, st.conv[sub], gw.in_ln, gw.in_proj, gw.conv_w, gw.neg_exp_a, gw.dt_bias
                    )
                    y_nki = self.gdn_rec_fn(st.mem[sub], k_nki, mv_nki, wv_nki, dec_nki)
                    h = self.gdn_post_fn(h, y_nki, z, gw.norm_w, gw.out_proj, gw.post_ln, gw.gate_up, gw.down_proj)
                aw = blk.attn
                q_nki, pos_nki, gate = self.attn_pre_fn(
                    h, pos, st.k_cache, st.v_cache, aw.in_ln, aw.qkv_proj, aw.q_norm, aw.k_norm
                )
                o_nki = self.attn_kv_fn(q_nki, st.k_cache, st.v_cache, pos_nki)
                h = self.attn_post_fn(h, o_nki, gate, aw.o_proj, aw.post_ln, aw.gate_up, aw.down_proj)
                # Drain every 3 blocks (36 ops) to stay well under NRT's 63-deep execution queue cap
                if bi in (2, 5):
                    wait(h)
            return h

        for bi, (blk, st) in enumerate(zip(self.blocks, states, strict=True)):
            for sub in range(3):
                gw = blk.gdn[sub]
                q, k, v, dec, beta, z = self.gdn_pre_fn(
                    h, active_mask, st.conv[sub], gw.in_ln, gw.in_proj, gw.conv_w, gw.neg_exp_a, gw.dt_bias
                )
                y = self.gdn_rec_fn(st.mem[sub], q, k, v, dec, beta, active_mask)
                h = self.gdn_post_fn(h, y, z, gw.norm_w, gw.out_proj, gw.post_ln, gw.gate_up, gw.down_proj)
            h = self.attn_layer_fn(h, pos, st.k_cache, st.v_cache, *blk.attn.as_tuple())
            # Drain mid-step to stay well under NRT's 63-deep execution queue cap
            if bi == 3 and self.dev.type == "neuron":
                wait(h)
        return h

    @torch.inference_mode()
    def step_from_embeds(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        states: list[Block4State],
        noise: torch.Tensor,
        guidance: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one step from precomputed embeddings ``x [B, H]`` BF16 on device."""
        am = self.register_all_active if active_mask is None else active_mask
        h = self._run_backbone(x, pos, states, am)
        return self.output_step(h, noise, guidance)

    @torch.inference_mode()
    def step_backbone_only(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        states: list[Block4State],
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run only the 32 LM layers (for prefill steps that don't need logits/audio)."""
        am = self.register_all_active if active_mask is None else active_mask
        return self._run_backbone(x, pos, states, am)

    @torch.inference_mode()
    def step(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor,
        user_latents: torch.Tensor,
        model_mask: torch.Tensor,
        user_mask: torch.Tensor,
        pos: torch.Tensor,
        states: list[Block4State],
        noise: torch.Tensor,
        guidance: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.embed_step(tokens, model_latents, user_latents, model_mask, user_mask)
        return self.step_from_embeds(x, pos, states, noise, guidance, active_mask=active_mask)
