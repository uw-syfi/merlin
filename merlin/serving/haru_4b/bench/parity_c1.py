"""C=1 Trainium2 parity and latency benchmark against CPU BF16 reference."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..codec import CodecStream
from ..config import HaruConfig
from ..model import load_haru_cpu, load_safetensors_state
from ..neuron.codec import NeuronVibeVoiceCodec
from ..neuron.lm import BF16, NeuronHaruLM
from ..neuron.runtime import device as neuron_device
from ..neuron.runtime import hbm_summary_gib, wait


def snr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    r = ref.float().reshape(-1)
    t = test.float().reshape(-1)
    sig = (r * r).mean().item()
    err = ((r - t) ** 2).mean().item()
    if err <= 0.0:
        return 120.0
    if sig <= 0.0:
        return 0.0
    import math

    return 10.0 * math.log10(sig / err)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/home/ec2-user/.cache/haru-4b")
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--parity-steps", type=int, default=6)
    ap.add_argument("--bench-iters", type=int, default=30)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--skip-codec-device", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    cfg = HaruConfig.from_file(ckpt / "config.json")

    print(f"[parity_c1] Loading CPU reference from {ckpt}...")
    t0 = time.perf_counter()
    ref_model = load_haru_cpu(ckpt, dtype=BF16)
    print(f"[parity_c1] CPU model loaded in {time.perf_counter() - t0:.2f}s")

    # Prepare deterministic inputs for parity steps
    g = torch.Generator().manual_seed(1234)
    tokens = [torch.tensor([cfg.pad_token_id if i % 2 == 0 else cfg.eop_token_id], dtype=torch.long) for i in range(args.parity_steps)]
    if ref_model.tokenizer is not None:
        ids = ref_model.tokenizer.encode("<|im_start|>system\nYou are Haru.<|im_end|>\n", add_special_tokens=False).ids
        for i in range(min(len(ids), args.parity_steps)):
            tokens[i] = torch.tensor([ids[i]], dtype=torch.long)

    audio_in = [0.2 * torch.randn(1, cfg.frame_samples, generator=g) for _ in range(args.parity_steps)]
    noises = [torch.randn(1, cfg.latent_dim, dtype=BF16, generator=g) for _ in range(args.parity_steps)]
    guid = torch.tensor([1.5], dtype=torch.float32)

    print("[parity_c1] Running CPU reference...")
    ref_cache = ref_model.new_cache(batch=1, max_len=args.max_seq)
    ref_codec = CodecStream(ref_model.codec, batch=1)
    stream_ids = torch.tensor([cfg.pad_token_id, cfg.eop_token_id], dtype=torch.long)

    ref_records = []
    prev_lat = torch.zeros(1, cfg.latent_dim, dtype=torch.float32)
    with torch.inference_mode():
        for step in range(args.parity_steps):
            u_lat = ref_codec.encode(audio_in[step])[:, 0].float()
            mm = torch.ones(1, dtype=BF16)
            um = torch.ones(1, dtype=BF16)
            emb = ref_model.embed(tokens[step][:, None], prev_lat[:, None], u_lat[:, None], mm[:, None], um[:, None])
            h = ref_model(emb, ref_cache)[:, -1]
            lg = ref_model.logits(h)
            sl = ref_model.logits_fp32(h, stream_ids)
            m_lat = ref_model.unscale_latents(ref_model.head.sample(h, noises[step], guid))
            wav = ref_codec.decode(m_lat[:, None])
            ref_records.append(
                {
                    "u_lat": u_lat.clone(),
                    "m_lat_in": prev_lat.clone(),
                    "h": h.clone(),
                    "lg": lg.clone(),
                    "sl": sl.clone(),
                    "m_lat_out": m_lat.clone(),
                    "wav": wav.clone(),
                }
            )
            prev_lat = m_lat

    del ref_model, ref_cache, ref_codec

    print(f"[parity_c1] Loading Trainium2 engine on neuron:{args.core} (max_seq={args.max_seq})...")
    t0 = time.perf_counter()
    state = load_safetensors_state(ckpt)
    dev = neuron_device(0)
    nlm = NeuronHaruLM(cfg, state, dev, batch_size=1, max_seq=args.max_seq, compile_graphs=True)
    nstates = nlm.allocate_states(1)

    ncodec = None
    enc_st = dec_st = None
    if not args.skip_codec_device:
        ncodec = NeuronVibeVoiceCodec(cfg.codec, state, dev, batch_size=1, compile_graphs=True)
        enc_st, dec_st = ncodec.init_states(1)
    del state
    print(f"[parity_c1] Weights moved & states allocated in {time.perf_counter() - t0:.2f}s")

    print("[parity_c1] Running Trainium2 parity steps (step 0 triggers compilation)...")
    parity_rows = []
    mm_dev = torch.ones(1, dtype=BF16).to(dev)
    um_dev = torch.ones(1, dtype=BF16).to(dev)
    guid_dev = guid.to(dev)

    t_compile_start = time.perf_counter()
    for step in range(args.parity_steps):
        rec = ref_records[step]
        tok_dev = tokens[step].to(dev)
        ml_dev = rec["m_lat_in"].to(dev)
        noise_dev = noises[step].to(dev)
        pos_dev = torch.tensor([step], dtype=torch.long).to(dev)

        if ncodec is not None:
            u_lat_dev, enc_st = ncodec.encode_frame(audio_in[step], enc_st)
            u_lat_cmp = u_lat_dev.cpu().float()[:, 0]
            enc_snr = snr_db(rec["u_lat"], u_lat_cmp)
            # Feed teacher-forced ref u_lat to isolate LM parity cleanly
            ul_dev = rec["u_lat"].to(dev)
        else:
            enc_snr = None
            ul_dev = rec["u_lat"].to(dev)

        h_n, lg_n, sl_n, lat_n = nlm.step(tok_dev, ml_dev, ul_dev, mm_dev, um_dev, pos_dev, nstates, noise_dev, guid_dev)
        h_c = h_n.cpu()
        lg_c = lg_n.cpu()
        sl_c = sl_n.cpu()
        lat_c = lat_n.cpu()

        if ncodec is not None:
            wav_n, dec_st = ncodec.decode_frame(rec["m_lat_out"][:, None], dec_st)
            dec_snr = snr_db(rec["wav"], wav_n.cpu())
        else:
            dec_snr = None

        if step == 0:
            print(f"[parity_c1] Compile + step 0 took {time.perf_counter() - t_compile_start:.2f}s")

        h_cos = float(F.cosine_similarity(rec["h"].float().reshape(1, -1), h_c.float().reshape(1, -1)).item())
        lat_cos = float(F.cosine_similarity(rec["m_lat_out"].float().reshape(1, -1), lat_c.float().reshape(1, -1)).item())
        lg_mae = float((rec["lg"] - lg_c).abs().mean().item())
        sl_max = float((rec["sl"] - sl_c).abs().max().item())
        top1_match = int(rec["lg"].argmax(dim=-1).item()) == int(lg_c.argmax(dim=-1).item())

        row = {
            "step": step,
            "h_cos": round(h_cos, 6),
            "lg_mae": round(lg_mae, 5),
            "stream_logits_max_diff": round(sl_max, 5),
            "top1_match": top1_match,
            "latent_cos": round(lat_cos, 6),
            "enc_snr_db": None if enc_snr is None else round(enc_snr, 2),
            "dec_snr_db": None if dec_snr is None else round(dec_snr, 2),
        }
        parity_rows.append(row)
        print(" ", row)

    # Steady-state latency benchmark
    print(f"[parity_c1] Benchmarking steady-state C=1 step ({args.bench_iters} iters)...")
    tok_dev = torch.tensor([cfg.pad_token_id], dtype=torch.long).to(dev)
    ml_dev = torch.zeros(1, cfg.latent_dim, dtype=torch.float32).to(dev)
    ul_dev = torch.zeros(1, cfg.latent_dim, dtype=torch.float32).to(dev)
    noise_dev = torch.zeros(1, cfg.latent_dim, dtype=BF16).to(dev)
    aud_dev = torch.zeros(1, 1, cfg.frame_samples, dtype=BF16).to(dev)
    lat_in_dev = torch.zeros(1, 1, cfg.latent_dim, dtype=BF16).to(dev)
    pos_dev = torch.tensor([10], dtype=torch.long).to(dev)

    # Warmup
    for _ in range(5):
        out = nlm.step(tok_dev, ml_dev, ul_dev, mm_dev, um_dev, pos_dev, nstates, noise_dev, guid_dev)
        wait(out)
        if ncodec is not None:
            e_out, enc_st = ncodec.encode_frame(aud_dev, enc_st)
            d_out, dec_st = ncodec.decode_frame(lat_in_dev, dec_st)
            wait(d_out)

    t_lm, t_enc, t_dec, t_tot = [], [], [], []
    for i in range(args.bench_iters):
        p_dev = torch.tensor([(10 + i) % args.max_seq], dtype=torch.long).to(dev)
        t0 = time.perf_counter()
        if ncodec is not None:
            e_out, enc_st = ncodec.encode_frame(aud_dev, enc_st)
            wait(e_out)
        t1 = time.perf_counter()
        out = nlm.step(tok_dev, ml_dev, ul_dev, mm_dev, um_dev, p_dev, nstates, noise_dev, guid_dev)
        wait(out)
        t2 = time.perf_counter()
        if ncodec is not None:
            d_out, dec_st = ncodec.decode_frame(lat_in_dev, dec_st)
            wait(d_out)
        t3 = time.perf_counter()
        t_enc.append((t1 - t0) * 1e3)
        t_lm.append((t2 - t1) * 1e3)
        t_dec.append((t3 - t2) * 1e3)
        t_tot.append((t3 - t0) * 1e3)

    def _stats(xs: list[float]) -> dict[str, float]:
        s = sorted(xs)
        return {
            "p50_ms": round(statistics.median(s), 2),
            "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
            "mean_ms": round(sum(s) / len(s), 2),
        }

    hbm = hbm_summary_gib(None)
    summary = {
        "batch_size": 1,
        "max_seq": args.max_seq,
        "frame_budget_ms": round(1000.0 / cfg.frame_rate, 2),
        "timing": {
            "codec_encode": _stats(t_enc),
            "lm_and_head": _stats(t_lm),
            "codec_decode": _stats(t_dec),
            "total_step": _stats(t_tot),
        },
        "hbm_gib": hbm,
        "parity": parity_rows,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
