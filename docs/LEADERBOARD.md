# Merlin Benchmarks & Leaderboard

Generated from `merlin/*/*/bench/results/*.json` via `python3 scripts/render_leaderboard.py`.
Raw artifacts and traces stay out of git; only validated scorecards are checked in.

| Project | Workload | Primary Metric | Value | Sim Pred (Δ) | Gate | Run | Date | Commit | Notes |
|---|---|---|---:|---:|---|---|---|---|---|
| `serving/ergo` | `agentx-uc-c1` | p90_tok/s/user | **35.1** | — | pass (fr A0/B3) | `j462` | 2026-12-06 | `3e1acea` | C1 pipelined DSPARK (ERGO_DSPARK_AHEAD=1), 99.5% pipelined, 3.1 tok/verify |
| `serving/ergo` | `agentx-uc-c1` | p90_tok/s/user | **29.3** | — | pass | `j357` | 2026-12-05 | `ergo-j357` | C1 DSPARK S=4 serial verify, block=16, window=32k |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **489.9** | 493.0 (+0.6%) | pass (fr A0/B2 + needles) | `j490` | 2026-12-06 | `25c7e6f` | Committed FP8 C32 profile + scheduler host-gap fix (6.7 ms gap) |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **361.4** | 393.0 (+8.7%) | pass (fr A0/B3 + needles) | `j459` | 2026-12-06 | `3e1acea` | FP8 KV (3900 dev / 24576 host), sp_resume_min=6144, pre-fe31c67 |
| `serving/ergo` | `agentx-uc-c32` | tok/s/chip | **256.4** | 276.0 (+7.6%) | pass (fr A0/B3) | `j382` | 2026-12-05 | `54384ac` | BF16 KV (2050 dev / 12288 host), block=1, pre-host-gap fix |
| `serving/ergo` | `agentx-uc-c32-1h` | tok/s/chip | **505.8** | 515.0 (+1.8%) | pass (0 errors, 366 reqs) | `j516` | 2026-12-06 | `7334d4f` | 1-hour steady-state FP8 C32 plain decode (q2-q3 steady 609-676 tok/s/chip) |
| `serving/glm5_flash` | `inferencex-8k1k-c64` | tok/s/chip | **456.1** | 459.0 (+0.6%) | pass (official R18 retained) | `R18` | 2026-11-20 | `ce90d05` | R17 + FP8 prefill MoE NKI kernel (no BF16 weight copy, 1650.2 ms 4096x8k prefill) |
| `serving/glm5_flash` | `inferencex-8k1k-c64` | tok/s/chip | **452.4** | 454.9 (+0.6%) | pass (official R17) | `R17` | 2026-11-19 | `23718f7` | Fused KDA decode kernel + RMS norms folded into fused mHC block boundaries |
| `serving/glm5_flash` | `inferencex-8k1k-c64` | tok/s/chip | **443.6** | 450.1 (+1.5%) | pass (official R14) | `R14` | 2026-11-19 | `aed9477` | NKI DSA decode front (scores + exact top-512 + gather list in one kernel) |
| `serving/glm5_flash` | `inferencex-8k1k-c64` | tok/s/chip | **419.4** | 427.3 (+1.9%) | pass (official R13) | `R13` | 2026-11-19 | `990cfa2` | Deterministic EP32 expert placement, fp32 cross-rank partials, chunk 4096 |
| `serving/haru_4b` | `duplex-c1-1core-4k` | step_p50_ms | **38.1** | — | pass | `trn2-nki-full-c1` | 2026-12-07 | `feat/haru-4b-trn2` | C=1 full-duplex with NKI GDN + NKI GQA + NKI Codec (LM 28.99ms + enc 4.51ms + dec 4.63ms; 3.50x faster than 133.3ms budget; h_cos 0.9997-1.0000) |
| `serving/haru_4b` | `duplex-max-hbm-4core-4k` | max_sessions_before_oom | **256.0** | — | pass | `trn2-nki-full-dp4-oom` | 2026-12-07 | `feat/haru-4b-trn2` | DP4 combined max C=256 (64/core @ 166.2ms, 1544.9 fps, 1.73x faster vs OptCodec, OOM @ 288); DP4 LM-only max C=320 (80/core @ 128.9ms REAL-TIME, KV OOM @ 352) |
| `serving/haru_4b` | `duplex-realtime-4core-4k` | realtime_sessions | **192.0** | — | pass | `trn2-nki-full-dp4-c192` | 2026-12-07 | `feat/haru-4b-trn2` | NKI GDN + NKI GQA + NKI Codec: DP4 combined C=192 (4x48) RT @ 130.3ms (1476.4 fps, zero pipeline latency, 6x baseline DP4); Pipe 3xLM+1xCodec C=192 RT @ 128.3ms (1496.7 fps); DP4 LM-only C=320 RT @ 128.9ms (2542.7 fps) |
| `serving/qwen3_8_27b` | `c64-1k1k-1chip` | tok/s/chip | **860.7** | — | pass (12-prompt Transformers greedy+logprobs) | `vibesys-r37` | 2026-11-04 | `round37` | From-scratch TP4 BF16 engine (194.8 -> 860.7 tok/s over 37 VibeSys rounds; wall 336s -> 76s): NKI GDN decode, NKI decode attn, pipelined decode, NKI prefill GEMM |
| `serving/qwen3_8_flash_next` | `profile-a-8k1k-c64` | tok/s/chip | **77.8** | — | pass (BF16 op tol + live checks; seed replay inherited_failed) | `vibesys-r12` | 2026-11-04 | `round12` | 48-layer BF16 ServingStudio+VibeSys engine (403.7 -> 1,245.1 total tok/s, 3.1x over 12 rounds): NKI MoE routing & active-expert decode MoE, exact masked-dense QSA prefill, balanced static MoE placement |
