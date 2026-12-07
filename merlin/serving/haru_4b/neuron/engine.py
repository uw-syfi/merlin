"""High-level batched Trainium2 full-duplex engine for Haru-4B.

Manages a fixed pool of ``batch_size`` concurrent full-duplex sessions on a single
Trainium2 NeuronCore (or TP group), sharing compiled LM, MeanFlow head, and VibeVoice
codec graphs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import HaruConfig
from ..model import load_safetensors_state, load_tokenizer
from ..prompt import build_prompt
from ..sampling import DryState, StreamDetokenizer, sample_token
from ..session import DuplexConfig, Frame
from .codec import NeuronVibeVoiceCodec
from .lm import BF16, NeuronHaruLM
from .runtime import device as neuron_device
from .runtime import hbm_summary_gib, wait


@dataclass
class _SlotContext:
    session_id: str
    config: DuplexConfig
    pos: int
    index: int
    token: int
    latent: torch.Tensor  # [64] FP32 on CPU
    force_text: int
    dry: DryState | None
    detokenizer: StreamDetokenizer
    generator: torch.Generator


class HaruNeuronEngine:
    """Batched full-duplex Haru-4B serving engine on Trainium2."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        batch_size: int = 1,
        max_seq: int = 4096,
        codec_microbatch: int = 8,
        device_index: int = 0,
        compile_graphs: bool = True,
        use_cpu: bool = False,
    ):
        self.ckpt = Path(checkpoint_dir).expanduser()
        self.cfg = HaruConfig.from_file(self.ckpt / "config.json")
        self.batch_size = batch_size
        self.max_seq = max_seq
        self.dev = torch.device("cpu") if use_cpu else neuron_device(device_index)
        self.codec_mb = min(batch_size, codec_microbatch) if codec_microbatch > 0 else batch_size
        if self.batch_size % self.codec_mb != 0:
            self.codec_mb = self.batch_size
        self.n_codec_chunks = self.batch_size // self.codec_mb

        tok_path = self.ckpt / "tokenizer.json"
        self.tokenizer = load_tokenizer(self.ckpt) if tok_path.is_file() else None

        state = load_safetensors_state(self.ckpt)
        self.lm = NeuronHaruLM(
            self.cfg,
            state,
            self.dev,
            batch_size=batch_size,
            max_seq=max_seq,
            compile_graphs=compile_graphs and not use_cpu,
        )
        self.lm_states = self.lm.allocate_states(batch_size)
        self.codec = NeuronVibeVoiceCodec(
            self.cfg.codec,
            state,
            self.dev,
            batch_size=self.codec_mb,
            compile_graphs=compile_graphs and not use_cpu,
        )
        # Keep a lightweight CPU codec copy for variable-length reference prompt encoding
        from ..codec import VibeVoiceCodec

        self._cpu_codec = VibeVoiceCodec(self.cfg.codec)
        codec_sd = {k[len("codec.") :]: v.to(BF16) for k, v in state.items() if k.startswith("codec.")}
        self._cpu_codec.load_state_dict(codec_sd, strict=True, assign=True)
        self._cpu_codec.eval().requires_grad_(False)
        del state

        self.enc_states = [self.codec.init_states(self.codec_mb)[0] for _ in range(self.n_codec_chunks)]
        self.dec_states = [self.codec.init_states(self.codec_mb)[1] for _ in range(self.n_codec_chunks)]

        self.slots: list[_SlotContext | None] = [None] * batch_size
        self._reserved: list[bool] = [False] * batch_size
        self._pad_id = self.cfg.pad_token_id
        self._eop_id = self.cfg.eop_token_id
        self._silent = {self._pad_id, self._eop_id}
        self._banned = sorted(
            self._silent | ({self.cfg.eos_token_id} if self.cfg.eos_token_id is not None else set())
        )
        self._zero_audio = torch.zeros(self.cfg.frame_samples, dtype=torch.float32)

        # Reusable host staging tensors for step_batch
        self._h_tok = torch.full((batch_size,), self._pad_id, dtype=torch.long)
        self._h_ml = torch.zeros(batch_size, self.cfg.latent_dim, dtype=torch.float32)
        self._h_ul = torch.zeros(batch_size, self.cfg.latent_dim, dtype=torch.float32)
        self._h_mm = torch.ones(batch_size, dtype=BF16)
        self._h_um = torch.ones(batch_size, dtype=BF16)
        self._h_pos = torch.zeros(batch_size, dtype=torch.long)
        self._h_guid = torch.full((batch_size,), 1.5, dtype=torch.float32)
        self._h_noise = torch.zeros(batch_size, self.cfg.latent_dim, dtype=BF16)

        self._reset_gdn_fn = self._make_reset_gdn_fn()

    def _make_reset_gdn_fn(self):
        def _reset_gdn(conv: torch.Tensor, mem: torch.Tensor, keep_mask: torch.Tensor):
            conv.copy_(torch.where(keep_mask[:, None, None], conv, torch.zeros_like(conv)))
            mem.copy_(torch.where(keep_mask[:, None, None, None], mem, torch.zeros_like(mem)))
            return conv

        if self.dev.type == "neuron":
            from .runtime import compile_fn

            return compile_fn(_reset_gdn)
        return _reset_gdn

    @torch.inference_mode()
    def warmup(self) -> float:
        """Compile and warm up all Neuron graphs once before serving."""
        t0 = time.perf_counter()
        tok = self._h_tok.to(self.dev)
        ml = self._h_ml.to(self.dev)
        ul = self._h_ul.to(self.dev)
        mm = self._h_mm.to(self.dev)
        um = self._h_um.to(self.dev)
        pos = self._h_pos.to(self.dev)
        noise = self._h_noise.to(self.dev)
        guid = self._h_guid.to(self.dev)
        aud = torch.zeros(self.codec_mb, 1, self.cfg.frame_samples, dtype=BF16).to(self.dev)
        lat = torch.zeros(self.codec_mb, 1, self.cfg.latent_dim, dtype=BF16).to(self.dev)

        for _ in range(2):
            eo, self.enc_states[0] = self.codec.encode_frame(aud, self.enc_states[0])
            out = self.lm.step(tok, ml, ul, mm, um, pos, self.lm_states, noise, guid)
            do, self.dec_states[0] = self.codec.decode_frame(lat, self.dec_states[0])
            wait(do)
            wait(out)
            wait(eo)

        self._reset_all_states()
        return time.perf_counter() - t0

    @torch.inference_mode()
    def _reset_all_states(self) -> None:
        keep_none = torch.zeros(self.batch_size, dtype=torch.bool).to(self.dev)
        last = None
        for st in self.lm_states:
            for c, m in zip(st.conv, st.mem, strict=True):
                last = self._reset_gdn_fn(c, m, keep_none)
        if last is not None:
            wait(last)
        self.enc_states = [self.codec.init_states(self.codec_mb)[0] for _ in range(self.n_codec_chunks)]
        self.dec_states = [self.codec.init_states(self.codec_mb)[1] for _ in range(self.n_codec_chunks)]

    @torch.inference_mode()
    def _reset_slot_state(self, slot: int) -> None:
        keep = torch.ones(self.batch_size, dtype=torch.bool)
        keep[slot] = False
        keep_dev = keep.to(self.dev)
        last = None
        for st in self.lm_states:
            for c, m in zip(st.conv, st.mem, strict=True):
                last = self._reset_gdn_fn(c, m, keep_dev)
        if last is not None:
            wait(last)
        ci, sub = divmod(slot, self.codec_mb)
        new_enc, new_dec = [], []
        for t in self.enc_states[ci]:
            tc = t.cpu().clone()
            tc[sub] = 0
            new_enc.append(tc.to(self.dev))
        for t in self.dec_states[ci]:
            tc = t.cpu().clone()
            tc[sub] = 0
            new_dec.append(tc.to(self.dev))
        self.enc_states[ci] = new_enc
        self.dec_states[ci] = new_dec

    def active_count(self) -> int:
        return sum(self._reserved)

    def allocate_slot(self) -> int | None:
        for i, used in enumerate(self._reserved):
            if not used:
                self._reserved[i] = True
                return i
        return None

    def release_slot(self, slot: int) -> None:
        self.slots[slot] = None
        self._reserved[slot] = False

    def _sample_from_output(
        self, ctx: _SlotContext, logits_row: torch.Tensor, stream_row: torch.Tensor
    ) -> int:
        cfg = ctx.config
        lg = logits_row.clone()
        if ctx.dry is not None:
            ctx.dry.apply(lg)
        lg[self._pad_id] = stream_row[0]
        lg[self._eop_id] = stream_row[1]
        if cfg.eop_bias:
            lg[self._eop_id] += cfg.eop_bias
        if ctx.force_text > 0:
            lg[self._banned] = float("-inf")
            ctx.force_text -= 1
        tok = int(sample_token(lg[None], cfg.temperature, cfg.top_k, cfg.top_p, ctx.generator)[0])
        if ctx.dry is not None:
            ctx.dry.update(tok)
        return tok

    @torch.inference_mode()
    def start_session(
        self,
        slot: int,
        session_id: str,
        system_prompt: str = "",
        reference: np.ndarray | torch.Tensor | None = None,
        config: DuplexConfig | None = None,
    ) -> Frame:
        """Reset ``slot``, prefill system card + voice reference, and emit frame 0."""
        t0 = time.perf_counter()
        cfg = config or DuplexConfig()
        gen = torch.Generator()
        if cfg.seed is None:
            gen.seed()
        else:
            gen.manual_seed(cfg.seed)

        ref_t = None
        if reference is not None and len(reference):
            limit = int(cfg.reference_seconds * self.cfg.sample_rate)
            ref_t = torch.as_tensor(reference, dtype=torch.float32).reshape(-1)[-limit:]

        prompt = build_prompt(
            self.cfg,
            self._cpu_codec,
            self.tokenizer,
            system_prompt=system_prompt,
            reference=ref_t,
            speak_first=cfg.speak_first,
            generator=gen,
        )
        n = prompt.length
        if n >= self.max_seq - 1:
            raise ValueError(f"prompt length {n} exceeds max_seq {self.max_seq}")

        self._reset_slot_state(slot)
        ctx = _SlotContext(
            session_id=session_id,
            config=cfg,
            pos=0,
            index=0,
            token=self._pad_id,
            latent=torch.zeros(self.cfg.latent_dim, dtype=torch.float32),
            force_text=1 if cfg.speak_first else 0,
            dry=DryState(cfg.dry, set(self._banned)) if cfg.dry else None,
            detokenizer=StreamDetokenizer(self.tokenizer, self._silent),
            generator=gen,
        )
        self.slots[slot] = ctx

        # Snapshot inactive/other slots' positions so prefill doesn't advance them;
        # we only update slot `slot` cleanly when batch_size == 1 or no other slot is active,
        # and otherwise run slot-targeted masked positions (note: full continuous prefill
        # writes only to `slot` when other active slots run their own step or dummy slot).
        # For clean prefill of `slot`, step through prompt positions 0..n-1:
        tok_buf = torch.full((self.batch_size,), self._pad_id, dtype=torch.long)
        ml_buf = torch.zeros(self.batch_size, self.cfg.latent_dim, dtype=torch.float32)
        ul_buf = torch.zeros(self.batch_size, self.cfg.latent_dim, dtype=torch.float32)
        mm_buf = torch.zeros(self.batch_size, dtype=BF16)
        um_buf = torch.zeros(self.batch_size, dtype=BF16)
        pos_buf = torch.full((self.batch_size,), self.max_seq - 1, dtype=torch.long)
        guid_buf = torch.full((self.batch_size,), cfg.guidance_scale, dtype=torch.float32)
        noise_buf = torch.zeros(self.batch_size, self.cfg.latent_dim, dtype=BF16)

        active_buf = torch.zeros(self.batch_size, dtype=torch.bool)
        active_buf[slot] = True
        active_dev = active_buf.to(self.dev)

        for p_idx in range(n):
            tok_buf[slot] = int(prompt.tokens[p_idx])
            ml_buf[slot] = prompt.model_latents[p_idx]
            ul_buf[slot] = prompt.user_latents[p_idx]
            mm_buf[slot] = 1.0 if bool(prompt.model_mask[p_idx]) else 0.0
            um_buf[slot] = 1.0 if bool(prompt.user_mask[p_idx]) else 0.0
            pos_buf[slot] = p_idx

            if p_idx < n - 1:
                x = self.lm.embed_step(
                    tok_buf.to(self.dev),
                    ml_buf.to(self.dev),
                    ul_buf.to(self.dev),
                    mm_buf.to(self.dev),
                    um_buf.to(self.dev),
                )
                self.lm.step_backbone_only(x, pos_buf.to(self.dev), self.lm_states, active_mask=active_dev)
            else:
                noise_buf[slot] = torch.randn(self.cfg.latent_dim, dtype=BF16, generator=gen)
                _, logits_d, sl_d, lat_d = self.lm.step(
                    tok_buf.to(self.dev),
                    ml_buf.to(self.dev),
                    ul_buf.to(self.dev),
                    mm_buf.to(self.dev),
                    um_buf.to(self.dev),
                    pos_buf.to(self.dev),
                    self.lm_states,
                    noise_buf.to(self.dev),
                    guid_buf.to(self.dev),
                    active_mask=active_dev,
                )
                logits_cpu = logits_d.cpu()[slot]
                sl_cpu = sl_d.cpu()[slot]
                lat_cpu = lat_d.cpu()[slot]

        ctx.pos = n
        tok_id = self._sample_from_output(ctx, logits_cpu, sl_cpu)
        ctx.token = tok_id
        ctx.latent = lat_cpu

        # Decode frame 0 audio through the slot's codec chunk
        ci, sub = divmod(slot, self.codec_mb)
        lat_chunk = torch.zeros(self.codec_mb, 1, self.cfg.latent_dim, dtype=BF16)
        lat_chunk[sub, 0] = lat_cpu.to(BF16)
        wav_d, self.dec_states[ci] = self.codec.decode_frame(lat_chunk, self.dec_states[ci])
        wav = wav_d.cpu().float()[sub].clamp(-1.0, 1.0).numpy()

        frame = Frame(
            audio=wav,
            token=tok_id,
            text=ctx.detokenizer.push(tok_id),
            index=0,
            seconds=time.perf_counter() - t0,
            done=ctx.pos >= min(cfg.max_frames, self.max_seq - 1),
        )
        ctx.index = 1
        return frame

    @torch.inference_mode()
    def step_batch(self, user_audio_by_slot: dict[int, np.ndarray | torch.Tensor]) -> dict[int, Frame]:
        """Advance all supplied active slots by one 133.3 ms full-duplex frame in one batched step."""
        t0 = time.perf_counter()
        if not user_audio_by_slot:
            return {}

        # 1. Encode user audio per codec microbatch chunk
        chunk_needed: dict[int, list[int]] = {}
        for slot in user_audio_by_slot:
            ci, _ = divmod(slot, self.codec_mb)
            chunk_needed.setdefault(ci, []).append(slot)

        for ci, chunk_slots in chunk_needed.items():
            aud_chunk = torch.zeros(self.codec_mb, self.cfg.frame_samples, dtype=torch.float32)
            for slot in chunk_slots:
                sub = slot - ci * self.codec_mb
                a = torch.as_tensor(user_audio_by_slot[slot], dtype=torch.float32).reshape(-1)
                if a.shape[0] != self.cfg.frame_samples:
                    raise ValueError(f"expected {self.cfg.frame_samples} samples, got {a.shape[0]}")
                aud_chunk[sub] = a
            mean_d, self.enc_states[ci] = self.codec.encode_frame(aud_chunk, self.enc_states[ci])
            mean_cpu = mean_d.cpu().float()[:, 0]  # [codec_mb, 64]
            for slot in chunk_slots:
                ctx = self.slots[slot]
                assert ctx is not None
                sub = slot - ci * self.codec_mb
                # Sample continuous user latent around codec mean (matching Haru reference)
                scale = torch.randn(1, dtype=torch.float32, generator=ctx.generator)
                eps = torch.randn(self.cfg.latent_dim, dtype=torch.float32, generator=ctx.generator)
                self._h_ul[slot] = mean_cpu[sub] + scale * (self.cfg.codec.latent_std / 0.8) * eps

        # 2. Prepare LM + MeanFlow inputs for all B slots
        self._h_pos.fill_(self.max_seq - 1)
        active_buf = torch.zeros(self.batch_size, dtype=torch.bool)
        for slot in user_audio_by_slot:
            ctx = self.slots[slot]
            assert ctx is not None
            active_buf[slot] = True
            self._h_tok[slot] = ctx.token
            self._h_ml[slot] = ctx.latent
            self._h_mm[slot] = 1.0
            self._h_um[slot] = 1.0
            self._h_pos[slot] = min(ctx.pos, self.max_seq - 1)
            self._h_guid[slot] = ctx.config.guidance_scale
            self._h_noise[slot] = torch.randn(self.cfg.latent_dim, dtype=BF16, generator=ctx.generator)

        _, logits_d, sl_d, lat_d = self.lm.step(
            self._h_tok.to(self.dev),
            self._h_ml.to(self.dev),
            self._h_ul.to(self.dev),
            self._h_mm.to(self.dev),
            self._h_um.to(self.dev),
            self._h_pos.to(self.dev),
            self.lm_states,
            self._h_noise.to(self.dev),
            self._h_guid.to(self.dev),
            active_mask=active_buf.to(self.dev),
        )
        logits_cpu = logits_d.cpu()
        sl_cpu = sl_d.cpu()
        lat_cpu = lat_d.cpu()

        # 3. Sample tokens and decode model audio per needed codec chunk
        new_tokens: dict[int, int] = {}
        for slot in user_audio_by_slot:
            ctx = self.slots[slot]
            assert ctx is not None
            tok_id = self._sample_from_output(ctx, logits_cpu[slot], sl_cpu[slot])
            ctx.token = tok_id
            ctx.latent = lat_cpu[slot]
            ctx.pos += 1
            new_tokens[slot] = tok_id

        wav_by_slot: dict[int, np.ndarray] = {}
        for ci, chunk_slots in chunk_needed.items():
            lat_chunk = torch.zeros(self.codec_mb, 1, self.cfg.latent_dim, dtype=BF16)
            for slot in chunk_slots:
                sub = slot - ci * self.codec_mb
                lat_chunk[sub, 0] = lat_cpu[slot].to(BF16)
            wav_d, self.dec_states[ci] = self.codec.decode_frame(lat_chunk, self.dec_states[ci])
            wav_cpu = wav_d.cpu().float().clamp(-1.0, 1.0).numpy()
            for slot in chunk_slots:
                sub = slot - ci * self.codec_mb
                wav_by_slot[slot] = wav_cpu[sub]

        elapsed = time.perf_counter() - t0
        frames: dict[int, Frame] = {}
        for slot in user_audio_by_slot:
            ctx = self.slots[slot]
            assert ctx is not None
            tok_id = new_tokens[slot]
            frames[slot] = Frame(
                audio=wav_by_slot[slot],
                token=tok_id,
                text=ctx.detokenizer.push(tok_id),
                index=ctx.index,
                seconds=elapsed,
                done=ctx.pos >= min(ctx.config.max_frames, self.max_seq - 1),
            )
            ctx.index += 1
        return frames

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "neuron" if self.dev.type == "neuron" else "cpu",
            "batch_size": self.batch_size,
            "max_seq": self.max_seq,
            "active_sessions": self.active_count(),
            "hbm_gib": hbm_summary_gib(None) if self.dev.type == "neuron" else {},
        }
