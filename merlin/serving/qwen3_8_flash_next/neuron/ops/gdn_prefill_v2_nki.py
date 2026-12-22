"""GDN prefill V2/V4 NKI kernels (`gdn_prefill_wy_v2` drop-in + `gdn_prefill_post_wy_v2` fused post-in_proj, Track B2).

Pure-BF16 weight kernels (100% CONTRACT-agentx.md:109-113 compliant — ZERO FP8 weight quantization!):
  1. `gdn_prefill_wy_v2` (drop-in aligned-layout WY kernel, zero `oob_mode.skip`):
     - Preserves `gdn_prefill_nki`'s silicon-proven fast primitives (I32 broadcast matmuls without WAR stalls,
       GpSimd rsqrt avoiding ScalarE activation-table flushes, and zero-RAW-stall parallel `pb`/`pin` matmuls).
     - Static `cpw` window-boundary SSM load/store skipping (`-7.6 us/L` proven in j512; skips 75% of SSM HWDGE DMAs).
     - Four selectable Schur schedules (`schur_mode` in `"base"`, `"interleave"`, `"quad64"`, `"quad64_tr"`):
       * `"base"`      : exact `wy_packed` Schur (`19` matmuls/head, zero regression baseline).
       * `"interleave"`: `bs=1` zero-matmul (`Inv_1 = LsI * M_OFF1`) + `kh`-interleaved Schur across all `VP` heads
                         with <= 6 live PSUM banks (silicon-proven `-112.7 us/L` in j516!).
       * `"quad64"`    : `"interleave"` for `bs=1..16` + `64x64` `P_inv` transpose at `bs=32` + `2 x 64x64` quadrant
                         Schur at `bs=64` (100% partition-0-aligned operands, zero cross-partition SBUF copies!).
       * `"quad64_tr"` : `"quad64"` + `kh`-interleaved `nc_transpose(Bn)` replacing `pin` matmuls at `bs=2..16`
                         (zero RAW stalls via `kh` overlap, cuts 4 more `128x128` matmuls/head!).
  2. `gdn_prefill_post_wy_v2` (V4 — ONE LNC2 kernel taking XLA `in_proj` `yT [Cin, T]` -> `(y_out, new_conv)`):
     - Keeps XLA `in_proj` (`361 us` on `21.1 MB` weight) and eliminates ALL `wy_window_inputs` glue (`247 us`!),
       `yh` HBM round-trip (`6.3 MB`), and XLA `out_proj` (`146 us`).
     - V4 optimizations eliminating j516's `+236 us` `wy_post` overhead:
       * Upfront 6-col exact `new_conv` (`cmask [W, 3, 6]` + `3` HWDGE `yT` taps = `720` elems vs `7.9M` elems!).
       * Decoupled `FB_POST = min(2, cpw)` `front(b)` with fresh per-tile `X` (zero WAR stall on `10.5 MB` `yT` DMA,
         `-13.5 KiB/part` SBUF -> zero spills even with `30 KiB/part` SBUF-resident `WO`!).
       * Full `NP = VP * NC = 96`-partition gates (`5` vs `80` `nc_transpose`s!).
       * Single-transpose fused RMSNorm -> `YO_T = OR^T * P["wz"]` directly (`-96` PE transposes/layer!) + yielded
         `sendrecv` overlapped with `prep(c + 1)` and local-heads-first `out_proj`.
     - Needs ONLY `wy_wo` (`7.8 MB/L` pure BF16; ZERO extra `in_proj` weight copies!).
  3. `gdn_prefill_fused_wy_v2` (full in-kernel `in_proj` variant kept for reference / ablation).

Neuron SDK 2.33 / Trainium2 invariants:
  - ZERO `oob_mode.skip` (100% `oob_mode=error` in MLIR).
  - ZERO `nc_n_gather`, ZERO `nl.power`, ZERO odd-width BF16 `nc_matmul`, ZERO PSUM->sliced-SBUF `tensor_tensor`.
  - Every `nc_matmul` starts at partition 0; every VectorE/ScalarE op matches exact partition ranges.
  - Distinct `__qualname__` with SHA-256 `SRC_TAG` per variant (B03).
"""

import hashlib
from pathlib import Path

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

from merlin.serving.qwen3_8_flash_next.neuron.ops.gdn_prefill_nki import (
    D,
    EPS,
    FB,
    KC,
    LEVELS,
    M_I,
    M_LVL,
    M_NEGL,
    M_ONES,
    M_STRICT,
    NK,
    NMASK,
    PIPE_DEPTH,
    PREP_PER_STEP,
    _interleave_steps,
)

BA_PAD = 8
PSUM_FMAX = 512


# ==================================================================================================== shared Schur V4
def _emit_schur_v3(LsI_g, DT_g, Ib, MLb, M_OFF1, P, KP, R, schur_mode="base"):
    """Generator computing `BT = D^T o (I + L)^{-T}` for all `KP` K-head groups (each `R` V-heads).
    Supports:
      - `"base"`      : exact `gdn_prefill_nki` per-kh Schur (19 matmuls/head, zero RAW stalls).
      - `"interleave"`: `bs=1` zero-matmul (`Inv_1 = LsI * M_OFF1`) + `kh`-interleaved `bs=2..64` (<= 6 PSUM banks).
      - `"quad64"`    : `"interleave"` for `bs=1..16` + `bs=32` `64x64` `P_inv` transpose + `bs=64` `2 x 64x64`
                        quadrant Schur (100% partition-0-aligned matmuls & zero cross-partition SBUF copies!).
      - `"quad64_tr"` : `"quad64"` + `kh`-interleaved `nc_transpose(Bn)` replacing `pin` matmuls for `bs=2..16`."""
    f32, bf16 = nl.float32, nl.bfloat16
    tens, vec, act = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar
    use_q64 = schur_mode in ("quad64", "quad64_tr")
    use_tr_pin = schur_mode == "quad64_tr"

    if schur_mode == "base":
        for kh in range(KP):
            LsI = LsI_g[kh]
            DT = DT_g[kh]
            Bm = [Ib] * R
            Inv = None
            for li, bs in enumerate(LEVELS):
                pp = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                for r in range(R):
                    nisa.nc_matmul(dst=pp[:, r, :], stationary=LsI[:, r, :], moving=Bm[r])
                IY = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=IY, data1=pp, data2=MLb[:, li, :].expand_dim(1).broadcast(1, R),
                                   op=nl.multiply, engine=vec)
                if bs == 1:
                    pin = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pin[:, r, :], stationary=IY[:, r, :], moving=Ib)
                    Inv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.activation(dst=Inv, op=nl.copy, data=pin)
                    Bm = [IY[:, r, :] for r in range(R)]
                elif bs < LEVELS[-1]:
                    pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv[:, r, :], moving=IY[:, r, :])
                    pin = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pin[:, r, :], stationary=IY[:, r, :], moving=Inv[:, r, :])
                    Bn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.activation(dst=Bn, op=nl.copy, data=pb)
                    Inv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    if li % 2 == 0:
                        nisa.tensor_copy(dst=Inv, src=pin, engine=vec)
                    else:
                        nisa.activation(dst=Inv, op=nl.copy, data=pin)
                    Bm = [Bn[:, r, :] for r in range(R)]
                else:
                    pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv[:, r, :], moving=IY[:, r, :])
                    BT = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=BT, data1=pb, data2=DT, op=nl.multiply, engine=vec)
                    P[("BT", kh)] = BT
                yield
        return

    # ---- Level 0 (bs = 1): ZERO matmuls! Inv_1 = LsI * M_OFF1, Bm_1 = nc_transpose(Inv_1) across all KP groups
    Inv_g, Bm_g = [], []
    for kh in range(KP):
        inv1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=inv1, data1=LsI_g[kh], data2=M_OFF1.expand_dim(1).broadcast(1, R),
                           op=nl.multiply, engine=vec)
        Inv_g.append(inv1)
    pb1_g = []
    for kh in range(KP):
        pb1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
        for r in range(R):
            nisa.nc_transpose(dst=pb1[:, r, :], data=Inv_g[kh][:, r, :], engine=tens)
        pb1_g.append(pb1)
    for kh in range(KP):
        bn1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=bn1, src=pb1_g[kh], engine=act if kh % 2 == 0 else vec)
        Bm_g.append(bn1)
    yield

    # ---- Levels bs = 2, 4, 8, 16 (and 32 if schur_mode == "interleave"): kh-interleaved, <= 6 live PSUM banks!
    last_full_li = 5 if use_q64 else 6  # 5 -> stops after bs=16; 6 -> stops after bs=32
    for li in range(1, last_full_li):
        ml_b = MLb[:, li, :].expand_dim(1).broadcast(1, R)
        pp_g = []
        for kh in range(KP):
            pp = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pp[:, r, :], stationary=LsI_g[kh][:, r, :], moving=Bm_g[kh][:, r, :])
            pp_g.append(pp)
        if KP == 2 and not use_tr_pin:
            # Peak PSUM = 6 banks <= 8; VectorE IY[0..1] & ScalarE Bn[0..1] overlap 100% with PE!
            IY0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY0, data1=pp_g[0], data2=ml_b, op=nl.multiply, engine=vec)
            pb0 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb0[:, r, :], stationary=Inv_g[0][:, r, :], moving=IY0[:, r, :])
            IY1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY1, data1=pp_g[1], data2=ml_b, op=nl.multiply, engine=vec)
            pin0 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pin0[:, r, :], stationary=IY0[:, r, :], moving=Inv_g[0][:, r, :])
            Bn0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Bn0, op=nl.copy, data=pb0)
            pb1 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb1[:, r, :], stationary=Inv_g[1][:, r, :], moving=IY1[:, r, :])
            Inv0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=Inv0, src=pin0, engine=vec)
            pin1 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pin1[:, r, :], stationary=IY1[:, r, :], moving=Inv_g[1][:, r, :])
            Bn1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Bn1, op=nl.copy, data=pb1)
            Inv1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=Inv1, src=pin1, engine=vec)
            Bm_g = [Bn0, Bn1]
            Inv_g = [Inv0, Inv1]
        elif KP == 2 and use_tr_pin:
            # Replace full 128x128 pin matmuls with kh-interleaved bf16 nc_transpose(Bn) (zero RAW stalls, <= 6 banks!)
            IY0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY0, data1=pp_g[0], data2=ml_b, op=nl.multiply, engine=vec)
            pb0 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb0[:, r, :], stationary=Inv_g[0][:, r, :], moving=IY0[:, r, :])
            IY1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY1, data1=pp_g[1], data2=ml_b, op=nl.multiply, engine=vec)
            pb1 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb1[:, r, :], stationary=Inv_g[1][:, r, :], moving=IY1[:, r, :])
            Bn0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Bn0, op=nl.copy, data=pb0)
            pin0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pin0[:, r, :], data=Bn0[:, r, :], engine=tens)
            Bn1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Bn1, op=nl.copy, data=pb1)
            Inv0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=Inv0, src=pin0, engine=vec)
            pin1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pin1[:, r, :], data=Bn1[:, r, :], engine=tens)
            Inv1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=Inv1, src=pin1, engine=vec)
            Bm_g = [Bn0, Bn1]
            Inv_g = [Inv0, Inv1]
        else:
            new_bm, new_inv = [], []
            for kh in range(KP):
                IY = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=IY, data1=pp_g[kh], data2=ml_b, op=nl.multiply, engine=vec)
                pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                for r in range(R):
                    nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv_g[kh][:, r, :], moving=IY[:, r, :])
                Bn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=Bn, op=nl.copy, data=pb)
                if use_tr_pin:
                    pin = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_transpose(dst=pin[:, r, :], data=Bn[:, r, :], engine=tens)
                else:
                    pin = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
                    for r in range(R):
                        nisa.nc_matmul(dst=pin[:, r, :], stationary=IY[:, r, :], moving=Inv_g[kh][:, r, :])
                Inv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=Inv, src=pin, engine=vec)
                new_bm.append(Bn)
                new_inv.append(Inv)
            Bm_g, Inv_g = new_bm, new_inv
        yield

    if not use_q64:
        # Final level bs = 64: kh-interleaved full 128x128
        ml6 = MLb[:, 6, :].expand_dim(1).broadcast(1, R)
        pp_g = []
        for kh in range(KP):
            pp = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pp[:, r, :], stationary=LsI_g[kh][:, r, :], moving=Bm_g[kh][:, r, :])
            pp_g.append(pp)
        IY_g = []
        for kh in range(KP):
            IY = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY, data1=pp_g[kh], data2=ml6, op=nl.multiply, engine=vec)
            IY_g.append(IY)
        pb_g = []
        for kh in range(KP):
            pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv_g[kh][:, r, :], moving=IY_g[kh][:, r, :])
            pb_g.append(pb)
        for kh in range(KP):
            BT = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=BT, data1=pb_g[kh], data2=DT_g[kh], op=nl.multiply, engine=vec)
            P[("BT", kh)] = BT
        yield
        return

    # ---- Level bs = 32 (li = 5) in "quad64" / "quad64_tr": ONLY need 64x64 P_inv = Bn[0:64, :, 0:64]^T!
    # Every operand strictly starts at partition 0 (zero cross-partition SBUF copies!).
    ml5 = MLb[:, 5, :].expand_dim(1).broadcast(1, R)
    pp5_g = []
    for kh in range(KP):
        pp = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=pp[:, r, :], stationary=LsI_g[kh][:, r, :], moving=Bm_g[kh][:, r, :])
        pp5_g.append(pp)
    if KP == 2:
        IY0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=IY0, data1=pp5_g[0], data2=ml5, op=nl.multiply, engine=vec)
        pb0 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=pb0[:, r, :], stationary=Inv_g[0][:, r, :], moving=IY0[:, r, :])
        IY1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=IY1, data1=pp5_g[1], data2=ml5, op=nl.multiply, engine=vec)
        pb1 = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=pb1[:, r, :], stationary=Inv_g[1][:, r, :], moving=IY1[:, r, :])
        Bn0 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Bn0, op=nl.copy, data=pb0)
        pin64_0 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.psum)
        for r in range(R):
            nisa.nc_transpose(dst=pin64_0[:, r, :], data=Bn0[0:64, r, 0:64], engine=tens)
        Bn1 = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=Bn1, op=nl.copy, data=pb1)
        P_inv0 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P_inv0, src=pin64_0, engine=vec)
        pin64_1 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.psum)
        for r in range(R):
            nisa.nc_transpose(dst=pin64_1[:, r, :], data=Bn1[0:64, r, 0:64], engine=tens)
        P_inv1 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P_inv1, src=pin64_1, engine=vec)
        Bm_g = [Bn0, Bn1]
        P_inv_g = [P_inv0, P_inv1]
    else:
        Bm_new, P_inv_g = [], []
        for kh in range(KP):
            IY = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=IY, data1=pp5_g[kh], data2=ml5, op=nl.multiply, engine=vec)
            pb = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pb[:, r, :], stationary=Inv_g[kh][:, r, :], moving=IY[:, r, :])
            Bn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=Bn, op=nl.copy, data=pb)
            pin64 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pin64[:, r, :], data=Bn[0:64, r, 0:64], engine=tens)
            pi = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pi, src=pin64, engine=vec)
            Bm_new.append(Bn)
            P_inv_g.append(pi)
        Bm_g = Bm_new
    yield

    # ---- Level bs = 64 (li = 6) in "quad64" / "quad64_tr": 100% partition-0-aligned 64x64 quadrant Schur!
    # Bm_g[kh][0:64, :, 64:128] == 0 exactly -> (LsI[:, 0:64])^T @ Bm[:, 64:128] = L_21^T @ Q^{-T} (partitions 0..127!)
    # Then UR64 = P_inv^T @ (-L_21^T Q^{-T}) = -P^{-T} L_21^T Q^{-T} (partitions 0..63!).
    pw64_g = []
    for kh in range(KP):
        p6 = nl.ndarray((64, R, 64), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=p6[:, r, :], stationary=LsI_g[kh][:, r, 0:64], moving=Bm_g[kh][:, r, 64:128])
        pw64_g.append(p6)
    pur64_g = []
    if KP == 2:
        w6_0 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=w6_0, op=nl.copy, data=pw64_g[0], scale=-1.0)
        u6_0 = nl.ndarray((64, R, 64), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=u6_0[:, r, :], stationary=P_inv_g[0][:, r, :], moving=w6_0[:, r, :])
        w6_1 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=w6_1, op=nl.copy, data=pw64_g[1], scale=-1.0)
        u6_1 = nl.ndarray((64, R, 64), dtype=f32, buffer=nl.psum)
        for r in range(R):
            nisa.nc_matmul(dst=u6_1[:, r, :], stationary=P_inv_g[1][:, r, :], moving=w6_1[:, r, :])
        pur64_g = [u6_0, u6_1]
    else:
        for kh in range(KP):
            w6 = nl.ndarray((64, R, 64), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=w6, op=nl.copy, data=pw64_g[kh], scale=-1.0)
            u6 = nl.ndarray((64, R, 64), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=u6[:, r, :], stationary=P_inv_g[kh][:, r, :], moving=w6[:, r, :])
            pur64_g.append(u6)
    for kh in range(KP):
        UR64 = nl.ndarray((64, R, 64), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=UR64, src=pur64_g[kh], engine=act)
        DT = DT_g[kh]
        BT = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
        # Same-partition SBUF-to-SBUF multiplies (0..63 on top half, 64..127 on bottom half — zero memset needed!)
        nisa.tensor_tensor(dst=BT[0:64, :, 0:64], data1=Bm_g[kh][0:64, :, 0:64],
                           data2=DT[0:64, :, 0:64], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=BT[0:64, :, 64:128], data1=UR64,
                           data2=DT[0:64, :, 64:128], op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=BT[64:128, :, :], data1=Bm_g[kh][64:128, :, :],
                           data2=DT[64:128, :, :], op=nl.multiply, engine=vec)
        P[("BT", kh)] = BT
    yield


# ==================================================================================================== 1. Drop-in WY V2/V3
def _wy_v2(yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows,
           cpw=1, schur_mode="base", ablate=None):
    """Optimized drop-in aligned-layout WY kernel (`oob_mode=error` on every DMA; `slots` shape `(1, 2 * NC)`)."""
    Cin, Tp = yT.shape
    C3, NC, _three = pre.shape
    NS, SW = ssm_rows.shape
    CT = C3 // D
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    VP = gaux.shape[1] // NC
    HV = VP * nprog
    HK = (C3 - HV * D) // (2 * D)
    Tc = NC * D
    kernel_assert(HK > 0 and HV % HK == 0 and C3 == (2 * HK + HV) * D and Cin == C3 + HV * D + 2 * HV,
                  f"gdn_prefill_wy_v2: Cin={Cin} C3={C3} HV={HV}")
    kernel_assert(tuple(gaux.shape) == (nprog, VP * NC, 2) and tuple(vmask.shape) == (VP * NC, D)
                  and tuple(cf.shape) == (D, 2, NC) and tuple(slots.shape) == (1, 2 * NC)
                  and Tp == Tc and NC % cpw == 0
                  and tuple(orow.shape) == (D, NC) and SW == HV * D * D and tuple(wconv.shape) == (D, CT, KC)
                  and tuple(masks.shape) == (D, NMASK, D) and tuple(nw.shape) == (D, 1),
                  f"gdn_prefill_wy_v2 shapes: yT {tuple(yT.shape)} pre {tuple(pre.shape)} cpw={cpw}")
    kernel_assert(HK % nprog == 0, f"gdn_prefill_wy_v2: {HK} K heads over {nprog} programs")
    R = HV // HK
    KP = HK // nprog
    k0, h0 = pid * KP, pid * VP
    NP = VP * NC
    C_BLK = 16 if (NC >= 16 and 16 * VP <= D) else min(NC, D // VP)
    kernel_assert(VP <= D and C_BLK >= 1, f"gdn_prefill_wy_v2: VP={VP} exceeds D={D}")
    VD = HV * D
    off_v, off_z = 2 * HK * D, C3
    off_b = C3 + VD
    NTL = 2 * KP + VP
    tile_rows = [(k0 + i) * D for i in range(KP)] + [(HK + k0 + i) * D for i in range(KP)] + \
                [off_v + (h0 + i) * D for i in range(VP)]
    tile_idx = [r // D for r in tile_rows]

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp = nisa.engine.sync
    hw, st = nisa.dge_mode.hwdge, nisa.dge_mode.none

    yh = nl.ndarray((Tc, VD), dtype=bf16, buffer=nl.shared_hbm)

    # ================= slot offsets (only window-start load & window-end store when cpw > 1)
    sl_sb = nl.ndarray((1, 2 * NC), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots, dge_mode=st)
    offs_l, offs_s = [None] * NC, [None] * NC
    for c in range(NC):
        if c % cpw == 0:
            o_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_, src=sl_sb[0:1, c:c + 1], engine=pool)
            offs_l[c] = o_
        if c % cpw == cpw - 1:
            o_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_, src=sl_sb[0:1, NC + c:NC + c + 1], engine=pool)
            offs_s[c] = o_

    # ================= constants (keep I32 for fast zero-WAR broadcast matmuls!)
    MK = nl.ndarray((D, NMASK, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=MK, src=masks, dge_mode=st)
    Ib = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Ib, src=MK[:, M_I, :], engine=vec)
    onesb2 = nl.ndarray((D, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=onesb2, value=1.0)
    strictb = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=strictb, src=MK[:, M_STRICT, :], engine=vec)
    MLb = nl.ndarray((D, len(LEVELS), D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=MLb, src=MK[:, M_LVL:M_LVL + len(LEVELS), :], engine=pool)
    I32 = MK[:, M_I, :]
    NEGL = MK[:, M_NEGL, :]
    M_OFF1 = None
    if schur_mode != "base":
        pm1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pm1, data=MLb[:, 0, :], engine=tens)
        M_OFF1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=M_OFF1, src=pm1, engine=vec)

    WC = nl.ndarray((D, CT, KC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=WC, src=wconv, dge_mode=st)
    NW = nl.ndarray((D, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=NW, src=nw, dge_mode=st)
    CF = nl.ndarray((D, 2, NC), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=CF, src=cf, dge_mode=st)

    # ================= gates (batched in <=128-partition C_BLK groups; 1 batch at T=2048, 2 batches at T=4096)
    TM_b, EGL_b = [], []
    for c0_g in range(0, NC, C_BLK):
        nc_b = min(C_BLK, NC - c0_g)
        p0_g = c0_g * VP
        np_b = nc_b * VP
        ABR = nl.ndarray((np_b, 2, D), dtype=bf16, buffer=nl.sbuf)
        for dc in range(nc_b):
            nisa.dma_copy(dst=ABR[dc * VP:(dc + 1) * VP],
                          src=yT.ap(pattern=[[Tp, VP], [HV * Tp, 2], [1, D]],
                                    offset=(off_b + h0) * Tp + (c0_g + dc) * D),
                          dge_mode=st)
        BR, AR = ABR[:, 0, :], ABR[:, 1, :]
        VM = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=VM, src=vmask.ap(pattern=[[D, np_b], [1, D]], offset=p0_g * D), dge_mode=st)
        GX = nl.ndarray((np_b, 2), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=GX, src=gaux.ap(pattern=[[2, np_b], [1, 2]], offset=(pid * NP + p0_g) * 2), dge_mode=st)
        spl = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=AR, bias=GX[:, 0:1])
        gg = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=gg, data=spl, op0=nl.multiply, operand0=GX[:, 1:2], op1=nl.multiply, operand1=VM)
        RW = nl.ndarray((np_b, NK, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar_cumulative(dst=RW[:, 0, :], src=gg, op0=nl.multiply, op1=nl.add, imm0=1.0)
        sgb = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sgb, op=nl.sigmoid, data=BR)
        nisa.tensor_tensor(dst=RW[:, 1, :], data1=sgb, data2=VM, op=nl.multiply, engine=vec)
        nisa.activation(dst=RW[:, 4, :], op=nl.exp, data=RW[:, 0, :])
        nisa.tensor_tensor(dst=RW[:, 2, :], data1=RW[:, 1, :], data2=RW[:, 4, :], op=nl.multiply, engine=vec)
        nisa.activation(dst=RW[:, 3, :], op=nl.exp, data=RW[:, 0, :], scale=-1.0, bias=RW[:, 0, D - 1:D])

        tm_ = nl.ndarray((D, NK, np_b), dtype=f32, buffer=nl.sbuf)
        for i in range(NK):
            ptm = nl.ndarray((D, np_b), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ptm, data=RW[:, i, :], engine=tens)
            nisa.tensor_copy(dst=tm_[:, i, :], src=ptm, engine=vec)
        pgl = nl.ndarray((D, np_b), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pgl, stationary=I32[:, D - 1:D].broadcast(1, D), moving=tm_[:, 0, :])
        egl_ = nl.ndarray((D, np_b), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=egl_, op=nl.exp, data=pgl)
        TM_b.append(tm_)
        EGL_b.append(egl_)

    def col(kind, h, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + h
        return TM_b[gb][:, kind, j:j + 1]

    def gcol_tm(kind, kh, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + kh * R
        return TM_b[gb][:, kind, j:j + R].expand_dim(2).broadcast(2, D)

    def gcol_egl(kh, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + kh * R
        return EGL_b[gb][:, j:j + R].expand_dim(2).broadcast(2, D)

    # ================= front: conv + SiLU + l2norm (SSA per-block fbuf[b] caps QK+YV SBUF at <=2 blocks!)
    fbuf = {}
    nblk = (NC + FB - 1) // FB

    def front(b):
        c0 = b * FB
        nb = min(FB, NC - c0)
        fb_qk = [nl.ndarray((D, nb, 2, D), dtype=bf16, buffer=nl.sbuf) for _ in range(KP)]
        fb_yv = [nl.ndarray((D, nb, D), dtype=bf16, buffer=nl.sbuf) for _ in range(VP)]
        fbuf[b] = (fb_qk, fb_yv)
        accs = []
        for l in range(NTL):
            r0 = tile_rows[l]
            X = nl.ndarray((D, FB, D + KC - 1), dtype=bf16, buffer=nl.sbuf)
            nisa.dma_copy(dst=X[:, 0:nb, KC - 1:D + KC - 1],
                          src=yT.ap(pattern=[[Tc, D], [D, nb], [1, D]], offset=r0 * Tc + c0 * D), dge_mode=st)
            nisa.dma_copy(dst=X[:, 0:nb, 0:KC - 1],
                          src=pre.ap(pattern=[[NC * (KC - 1), D], [KC - 1, nb], [1, KC - 1]],
                                     offset=r0 * NC * (KC - 1) + c0 * (KC - 1)), dge_mode=st)
            ti = tile_idx[l]
            acc = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=acc[:, 0:nb, :], op=nl.copy, data=X[:, 0:nb, 0:D], scale=WC[:, ti, 0:1])
            for j in range(1, KC):
                acc2 = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=acc2[:, 0:nb, :], data=X[:, 0:nb, j:j + D], op0=nl.multiply,
                                          operand0=WC[:, ti, j:j + 1], op1=nl.add, operand1=acc[:, 0:nb, :])
                acc = acc2
            accs.append(acc)
            if l % 2 == 1:
                yield
        ys = []
        for l in range(NTL):
            if l >= 2 * KP:
                nisa.activation(dst=fb_yv[l - 2 * KP], op=nl.silu, data=accs[l][:, 0:nb, :])
            else:
                y = nl.ndarray((D, FB, D), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=y[:, 0:nb, :], op=nl.silu, data=accs[l][:, 0:nb, :])
                ys.append(y)
        yield
        for l in range(2 * KP):
            y = ys[l]
            sq = nl.ndarray((D, FB, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=sq[:, 0:nb, :], op=nl.square, data=y[:, 0:nb, :])
            pst = nl.ndarray((D, FB, 2), dtype=f32, buffer=nl.psum)
            for i in range(nb):
                nisa.nc_matmul(dst=pst[:, i, :], stationary=sq[:, i, :], moving=onesb2)
            sst = nl.ndarray((D, FB), dtype=f32, buffer=nl.sbuf)
            for i in range(nb):
                if l < KP:
                    nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                       op1=nl.multiply, operand1=float(D), engine=vec)
                else:
                    nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                       engine=vec)
            rnt = nl.ndarray((D, FB), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rnt[:, 0:nb], data=sst[:, 0:nb], op0=nl.rsqrt, operand0=0.0, engine=pool)
            prn = nl.ndarray((D, FB, D), dtype=f32, buffer=nl.psum)
            for i in range(nb):
                nisa.nc_matmul(dst=prn[:, i, :], stationary=rnt[:, i:i + 1].broadcast(1, D), moving=I32)
            nisa.tensor_tensor(dst=sq[:, 0:nb, :], data1=y[:, 0:nb, :], data2=prn[:, 0:nb, :],
                               op=nl.multiply, engine=vec)
            nisa.tensor_copy(dst=fb_qk[l % KP][:, :, l // KP, :], src=sq[:, 0:nb, :], engine=vec)
            yield

    # ================= per-chunk prep (static cpw SSM skip + I32 decays + _emit_schur_v3)
    sdt = ssm_rows.dtype

    def prep(c, P):
        do_load_ssm = (ablate != "no_ssm_dma") and (c % cpw == 0)
        if do_load_ssm:
            SL = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=SL, src=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                                  scalar_offset=offs_l[c], indirect_dim=0),
                          dge_mode=hw, engine=sp)
            fsl = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=fsl, op=nl.copy, data=SL, scale=CF[:, 0, c:c + 1])
            P["fsl"] = fsl
        zc = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=zc, src=yT.ap(pattern=[[Tc, D], [D * Tc, VP], [1, D]],
                                        offset=(off_z + h0 * D) * Tc + c * D), dge_mode=st)
        sz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sz, op=nl.sigmoid, data=zc)
        wz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=wz, op=nl.copy, data=sz, scale=NW[:, 0:1])
        P["wz"] = wz

        ld = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            pg = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pg[:, r, :], stationary=col(0, kh * R + r, c).broadcast(1, D), moving=I32)
            for r in range(R):
                h = kh * R + r
                nisa.scalar_tensor_tensor(dst=ld[:, h, :], data=pg[:, r, :], op0=nl.subtract,
                                          operand0=col(0, h, c), op1=nl.add, operand1=NEGL)
        DTA = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=DTA, op=nl.exp, data=ld)
        yield

        fb_qk, fb_yv = fbuf[c // FB]
        sub = c % FB
        LsI_g, DT_g = [], []
        for kh in range(KP):
            hs = [kh * R + r for r in range(R)]
            kn_c = fb_qk[kh][:, sub, 1, :]
            DT = DTA[:, kh * R:(kh + 1) * R, :]
            DT_g.append(DT)
            pqk = nl.ndarray((D, 2, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pqk, stationary=kn_c, moving=fb_qk[kh][:, sub, :, :])
            LsI = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                ls = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ls, data=pqk[:, 1, :], op0=nl.multiply, operand0=col(1, h, c),
                                          op1=nl.multiply, operand1=strictb)
                nisa.tensor_tensor(dst=LsI[:, r, :], data1=ls, data2=Ib, op=nl.add, engine=pool)
            LsI_g.append(LsI)
            QKD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=QKD, data1=pqk[:, 0, :].expand_dim(1).broadcast(1, R), data2=DT,
                               op=nl.multiply, engine=vec)
            P[("QKD", kh)] = QKD
            yield
            pv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r, h in enumerate(hs):
                nisa.nc_transpose(dst=pv[:, r, :], data=fb_yv[h][:, sub, :], engine=tens)
            pk = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pk, data=kn_c, engine=tens)
            BV = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            KD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                nisa.activation(dst=BV[:, r, :], op=nl.copy, data=pv[:, r, :], scale=col(1, h, c))
                nisa.activation(dst=KD[:, r, :], op=nl.copy, data=pk, scale=col(3, h, c))
            P[("BV", kh)], P[("KD", kh)] = BV, KD
            yield

        if ablate == "no_schur":
            for kh in range(KP):
                BT = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=BT, src=DT_g[kh], engine=vec)
                P[("BT", kh)] = BT
            yield
        else:
            yield from _emit_schur_v3(LsI_g, DT_g, Ib, MLb, M_OFF1, P, KP, R, schur_mode=schur_mode)

    # ================= serial chain (static cpw SSM skip + GpSimd rsqrt)
    state = {}
    S0 = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=S0, value=0.0, engine=pool)
    state["S"] = S0

    def chain(c, P):
        Sp = state["S"]
        do_load_ssm = (ablate != "no_ssm_dma") and (c % cpw == 0)
        do_store_ssm = (ablate != "no_ssm_dma") and (c % cpw == cpw - 1)
        if do_load_ssm:
            Se = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=Se, data=Sp, op0=nl.multiply, operand0=CF[:, 1, c:c + 1], op1=nl.add,
                                      operand1=P["fsl"])
        else:
            Se = Sp
        So = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=So, op=nl.copy, data=Se)
        yield
        fb_qk, _ = fbuf[c // FB]
        sub = c % FB
        pks, pqs = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=a, stationary=fb_qk[kh][:, sub, 1, :], moving=So[:, kh * R:(kh + 1) * R, :])
            nisa.nc_matmul(dst=b, stationary=fb_qk[kh][:, sub, 0, :], moving=So[:, kh * R:(kh + 1) * R, :])
            pks.append(a)
            pqs.append(b)
        SeE = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=SeE[:, kh * R:(kh + 1) * R, :], data1=Se[:, kh * R:(kh + 1) * R, :],
                               data2=gcol_egl(kh, c), op=nl.multiply, engine=vec)
        yield
        BVEC, QS = [], []
        for kh in range(KP):
            bk = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bk, data1=pks[kh], data2=gcol_tm(2, kh, c), op=nl.multiply, engine=vec)
            bv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bv, data1=P[("BV", kh)], data2=bk, op=nl.subtract, engine=vec)
            BVEC.append(bv)
            qs = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            for r in range(R):
                nisa.activation(dst=qs[:, r, :], op=nl.copy, data=pqs[kh][:, r, :], scale=col(4, kh * R + r, c))
            QS.append(qs)
        yield
        pvn = []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("BT", kh)][:, r, :], moving=BVEC[kh][:, r, :])
            pvn.append(a)
        yield
        VN = []
        for kh in range(KP):
            vn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=vn, op=nl.copy, data=pvn[kh])
            VN.append(vn)
        yield
        po, pS = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("QKD", kh)][:, r, :], moving=VN[kh][:, r, :])
                nisa.nc_matmul(dst=b[:, r, :], stationary=P[("KD", kh)][:, r, :], moving=VN[kh][:, r, :])
            po.append(a)
            pS.append(b)
        yield
        Sn = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        OB = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=Sn[:, kh * R:(kh + 1) * R, :], data1=SeE[:, kh * R:(kh + 1) * R, :],
                               data2=pS[kh], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=OB[:, kh * R:(kh + 1) * R, :], data1=QS[kh], data2=po[kh], op=nl.add,
                               engine=vec)
        if do_store_ssm:
            if sdt != f32:
                S_out = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=S_out, src=Sn, engine=vec)
                s_src = S_out
            else:
                s_src = Sn
            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                          scalar_offset=offs_s[c], indirect_dim=0),
                          src=s_src, dge_mode=hw, engine=sp)
        state["S"] = Sn
        yield
        ss = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        for h in range(VP):
            junk = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation_reduce(dst=junk, op=nl.square, data=OB[:, h, :], reduce_op=nl.add,
                                   reduce_res=ss[:, h:h + 1])
        mse = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                           engine=vec)
        rs = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        OR = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=OR, data1=OB, data2=rs.expand_dim(2).broadcast(2, D), op=nl.multiply, engine=vec)
        YO = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            pw = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pw[:, r, :], data=P["wz"][:, kh * R + r, :], engine=tens)
            nisa.tensor_tensor(dst=YO[:, kh * R:(kh + 1) * R, :], data1=OR[:, kh * R:(kh + 1) * R, :], data2=pw,
                               op=nl.multiply, engine=vec)
        nisa.dma_copy(dst=yh.ap(pattern=[[VD, D], [D, VP], [1, D]], offset=c * D * VD + h0 * D), src=YO,
                      dge_mode=st)
        yield

    fgen = {}

    def drain(g):
        for _ in g:
            pass

    def ensure_front(blk):
        if blk not in fgen:
            fgen[blk] = front(blk)
        drain(fgen[blk])

    preps = [dict() for _ in range(NC)]
    gens = {}
    ensure_front(0)
    drain(prep(0, preps[0]))
    for c in range(NC):
        live = []
        for i in range(c + 1, min(NC, c + 1 + PIPE_DEPTH)):
            if i not in gens:
                ensure_front(i // FB)
                gens[i] = prep(i, preps[i])
            live.append(gens[i])
        nxt = c // FB + 1
        if nxt < nblk:
            if nxt not in fgen:
                fgen[nxt] = front(nxt)
            live.append(fgen[nxt])
        _interleave_steps(chain(c, preps[c]), live, PREP_PER_STEP)
        if (c + 1) in gens:
            drain(gens.pop(c + 1))
        preps[c] = None
        if c % FB == FB - 1 or c == NC - 1:
            fbuf.pop(c // FB, None)
    return yh


# ==================================================================================================== 2. Fused Post-in_proj WY V4
def _wy_post_v2(yT, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask, slots,
                cpw=4, schur_mode="interleave", ablate=None):
    """V4 fused post-in_proj LNC2 prefill GDN kernel (Track B2):
    Takes XLA `yT = w_qkvzba @ x^T` (`[Cin, T]` bf16) -> returns `(y_out [T, H] bf16, new_conv [W, C3, 3] bf16)`
    with in-place `ssm_rows` write at window end.

    V4 cures every µs of j516's `+236 us` `wy_post` overhead:
      1. Upfront 6-col exact `new_conv` (`cmask [W, 3, 6]` fp32 + `slots [1, 3*W]`): `720` elems vs `7.9M`!
      2. Decoupled `FB_POST = min(2, cpw)` `front(b)` with fresh per-tile `X` (zero WAR on `10.5 MB` `yT` DMA,
         `-13.5 KiB/part` SBUF -> zero spills with resident `WO`!).
      3. Full `NP = VP * NC = 96`-partition gates (`5` vs `80` `nc_transpose`s!).
      4. Single-transpose fused RMSNorm -> `YO_T = OR^T * P["wz"]` directly (`-96` PE transposes/layer!) +
         yielded `sendrecv` overlapped with `prep(c + 1)` and local-heads-first `out_proj`."""
    Cin, T = yT.shape
    NC = T // D
    W = NC // cpw
    Tw = cpw * D
    FB_POST = min(2, cpw)
    T_fb = FB_POST * D
    nblk = NC // FB_POST
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    NP = vmask.shape[0]
    VP = NP // NC
    HV = VP * nprog
    HO = wo.shape[3]
    H = HO * nprog
    CT = wconv.shape[1]
    C3 = CT * D
    HK = (C3 - HV * D) // (2 * D)
    R = HV // HK
    KP = HK // nprog
    k0, h0 = pid * KP, pid * VP
    NTL = 2 * KP + VP
    off_v, off_z = 2 * HK * D, C3
    off_b = C3 + HV * D
    tile_rows = [(k0 + i) * D for i in range(KP)] + [(HK + k0 + i) * D for i in range(KP)] + \
                [off_v + (h0 + i) * D for i in range(VP)]
    tile_idx = [r // D for r in tile_rows]
    tile_groups = [(0, KP), (KP, KP), (2 * KP, VP)]

    C_BLK = 16 if (NC >= 16 and 16 * VP <= D) else min(NC, D // VP)

    kernel_assert(nprog == 2 and T % D == 0 and NC % cpw == 0 and cpw <= 4 and VP <= D and C_BLK >= 1
                  and HK > 0 and HV % HK == 0 and HK % nprog == 0
                  and C3 == (2 * HK + HV) * D and Cin == C3 + HV * D + 2 * HV,
                  f"gdn_prefill_post_wy_v2 dims: Cin={Cin} T={T} HK={HK} HV={HV} cpw={cpw} NP={NP}")
    kernel_assert(tuple(wo.shape) == (nprog, D, HV, HO)
                  and conv_rows.shape[1:] == (C3, KC - 1) and ssm_rows.shape[1] == HV * D * D
                  and tuple(vmask.shape) == (NP, D) and tuple(cf.shape) == (D, 2, W)
                  and tuple(gaux.shape) == (nprog, NP, 2) and tuple(wconv.shape) == (D, CT, KC)
                  and tuple(nw.shape) == (D, 1) and tuple(masks.shape) == (D, NMASK, D)
                  and tuple(cmask.shape) == (W, KC - 1, 6) and tuple(slots.shape) == (1, 3 * W),
                  f"gdn_prefill_post_wy_v2 shapes: wo={tuple(wo.shape)} cmask={tuple(cmask.shape)} slots={tuple(slots.shape)}")

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    cdt, sdt = conv_rows.dtype, ssm_rows.dtype
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp = nisa.engine.sync
    hw, st = nisa.dge_mode.hwdge, nisa.dge_mode.none

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((W, C3, KC - 1), dtype=bf16, buffer=nl.shared_hbm)

    # ================= slots + resident WO + constants (WO DMA overlaps gates + win_pre + front(0)!)
    sl_sb = nl.ndarray((1, 3 * W), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots, dge_mode=st)
    offs_lw, offs_sw, offs_cw = [], [], []
    for w in range(W):
        ol = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        os_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        oc = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ol, src=sl_sb[0:1, w:w + 1], engine=pool)
        nisa.tensor_copy(dst=os_, src=sl_sb[0:1, W + w:W + w + 1], engine=pool)
        nisa.tensor_copy(dst=oc, src=sl_sb[0:1, 2 * W + w:2 * W + w + 1], engine=pool)
        offs_lw.append(ol)
        offs_sw.append(os_)
        offs_cw.append(oc)

    out_chunks = [(c0_, min(PSUM_FMAX, HO - c0_)) for c0_ in range(0, HO, PSUM_FMAX)]
    WO = None
    if ablate != "no_outproj":
        WO = nl.ndarray((D, HV, HO), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=WO, src=wo[pid], dge_mode=st)

    CF = nl.ndarray((D, 2, W), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=CF, src=cf, dge_mode=st)
    WC_p = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    for g0, gn in tile_groups:
        nisa.dma_copy(dst=WC_p[:, g0:g0 + gn, :], src=wconv[:, tile_idx[g0]:tile_idx[g0] + gn, :], dge_mode=st)

    MK = nl.ndarray((D, NMASK, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=MK, src=masks, dge_mode=st)
    Ib = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Ib, src=MK[:, M_I, :], engine=vec)
    onesb2 = nl.ndarray((D, 2), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=onesb2, value=1.0)
    strictb = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=strictb, src=MK[:, M_STRICT, :], engine=vec)
    MLb = nl.ndarray((D, len(LEVELS), D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=MLb, src=MK[:, M_LVL:M_LVL + len(LEVELS), :], engine=pool)
    I32 = MK[:, M_I, :]
    NEGL = MK[:, M_NEGL, :]
    M_OFF1 = None
    if schur_mode != "base":
        pm1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pm1, data=MLb[:, 0, :], engine=tens)
        M_OFF1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=M_OFF1, src=pm1, engine=vec)
    NW = nl.ndarray((D, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=NW, src=nw, dge_mode=st)

    # ================= fast upfront 6-col exact win_pre[w] & new_conv[w] (720 elems vs 7.9M!)
    prev_taps = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=prev_taps, value=0.0)
    win_pre = []
    for w in range(W):
        cs_b = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        if cdt == bf16:
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=cs_b[:, g0:g0 + gn, :],
                              src=conv_rows.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                               offset=tile_rows[g0] * (KC - 1), scalar_offset=offs_lw[w],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp)
        else:
            cs_raw = nl.ndarray((D, NTL, KC - 1), dtype=cdt, buffer=nl.sbuf)
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=cs_raw[:, g0:g0 + gn, :],
                              src=conv_rows.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                               offset=tile_rows[g0] * (KC - 1), scalar_offset=offs_lw[w],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp)
            nisa.tensor_copy(dst=cs_b, src=cs_raw, engine=vec)

        yt3 = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        for g0, gn in tile_groups:
            nisa.dma_copy(dst=yt3[:, g0:g0 + gn, :],
                          src=yT.ap(pattern=[[T, D], [D * T, gn], [1, KC - 1]],
                                    offset=tile_rows[g0] * T, scalar_offset=offs_cw[w], indirect_dim=1),
                          dge_mode=hw, engine=sp)

        pt_f = nl.ndarray((D, NTL, KC - 1), dtype=f32, buffer=nl.sbuf)
        cs_f = nl.ndarray((D, NTL, KC - 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=pt_f, op=nl.copy, data=prev_taps, scale=CF[:, 1, w:w + 1])
        nisa.activation(dst=cs_f, op=nl.copy, data=cs_b, scale=CF[:, 0, w:w + 1])
        wp = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=wp, data1=pt_f, data2=cs_f, op=nl.add, engine=vec)
        win_pre.append(wp)

        cm6_w = nl.ndarray((D, KC - 1, 6), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cm6_w,
                      src=cmask.ap(pattern=[[0, D], [6, KC - 1], [1, 6]], offset=w * (KC - 1) * 6),
                      dge_mode=st)
        six_c = nl.ndarray((D, 6, NTL), dtype=bf16, buffer=nl.sbuf)
        for t in range(KC - 1):
            nisa.tensor_copy(dst=six_c[:, t, :], src=wp[:, :, t], engine=vec)
            nisa.tensor_copy(dst=six_c[:, KC - 1 + t, :], src=yt3[:, :, t], engine=vec)
        nc_w = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        for t in range(KC - 1):
            acc_t = nl.ndarray((D, NTL), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=acc_t, op=nl.copy, data=six_c[:, 0, :], scale=cm6_w[:, t, 0:1])
            for j in range(1, 6):
                acc_t2 = nl.ndarray((D, NTL), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=acc_t2, data=six_c[:, j, :], op0=nl.multiply,
                                          operand0=cm6_w[:, t, j:j + 1], op1=nl.add, operand1=acc_t)
                acc_t = acc_t2
            nisa.tensor_copy(dst=nc_w[:, :, t], src=acc_t, engine=vec)
        prev_taps = nc_w
        for g0, gn in tile_groups:
            nisa.dma_copy(dst=new_conv.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                          offset=(w * C3 + tile_rows[g0]) * (KC - 1)),
                          src=nc_w[:, g0:g0 + gn, :], dge_mode=st)

    # ================= batched <=128-partition gates (1 batch of 96 at T=2048/W=4; 2 batches of 96 at T=4096/W=8)
    TM_b, EGL_b = [], []
    for c0_g in range(0, NC, C_BLK):
        nc_b = min(C_BLK, NC - c0_g)
        p0_g = c0_g * VP
        np_b = nc_b * VP
        ABR = nl.ndarray((np_b, 2, D), dtype=bf16, buffer=nl.sbuf)
        for dc in range(nc_b):
            nisa.dma_copy(dst=ABR[dc * VP:(dc + 1) * VP],
                          src=yT.ap(pattern=[[T, VP], [HV * T, 2], [1, D]],
                                    offset=(off_b + h0) * T + (c0_g + dc) * D),
                          dge_mode=st)
        BR, AR = ABR[:, 0, :], ABR[:, 1, :]
        VM = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=VM, src=vmask.ap(pattern=[[D, np_b], [1, D]], offset=p0_g * D), dge_mode=st)
        GX = nl.ndarray((np_b, 2), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=GX, src=gaux.ap(pattern=[[2, np_b], [1, 2]], offset=(pid * NP + p0_g) * 2), dge_mode=st)
        spl = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=spl, op=nl.softplus, data=AR, bias=GX[:, 0:1])
        gg = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=gg, data=spl, op0=nl.multiply, operand0=GX[:, 1:2], op1=nl.multiply, operand1=VM)
        RW = nl.ndarray((np_b, NK, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar_cumulative(dst=RW[:, 0, :], src=gg, op0=nl.multiply, op1=nl.add, imm0=1.0)
        sgb = nl.ndarray((np_b, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sgb, op=nl.sigmoid, data=BR)
        nisa.tensor_tensor(dst=RW[:, 1, :], data1=sgb, data2=VM, op=nl.multiply, engine=vec)
        nisa.activation(dst=RW[:, 4, :], op=nl.exp, data=RW[:, 0, :])
        nisa.tensor_tensor(dst=RW[:, 2, :], data1=RW[:, 1, :], data2=RW[:, 4, :], op=nl.multiply, engine=vec)
        nisa.activation(dst=RW[:, 3, :], op=nl.exp, data=RW[:, 0, :], scale=-1.0, bias=RW[:, 0, D - 1:D])

        tm_ = nl.ndarray((D, NK, np_b), dtype=f32, buffer=nl.sbuf)
        for i in range(NK):
            ptm = nl.ndarray((D, np_b), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ptm, data=RW[:, i, :], engine=tens)
            nisa.tensor_copy(dst=tm_[:, i, :], src=ptm, engine=vec)
        pgl = nl.ndarray((D, np_b), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pgl, stationary=I32[:, D - 1:D].broadcast(1, D), moving=tm_[:, 0, :])
        egl_ = nl.ndarray((D, np_b), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=egl_, op=nl.exp, data=pgl)
        TM_b.append(tm_)
        EGL_b.append(egl_)

    def col(kind, h, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + h
        return TM_b[gb][:, kind, j:j + 1]

    def gcol_tm(kind, kh, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + kh * R
        return TM_b[gb][:, kind, j:j + R].expand_dim(2).broadcast(2, D)

    def gcol_egl(kh, c):
        gb = c // C_BLK
        j = (c - gb * C_BLK) * VP + kh * R
        return EGL_b[gb][:, j:j + R].expand_dim(2).broadcast(2, D)

    # ================= decoupled FB_POST = min(2, cpw) front(b): SSA per-block fbuf[b] (10 KiB/part vs 80 KiB at T=4096!)
    fbuf = {}

    def front(b):
        c0 = b * FB_POST
        w = c0 // cpw
        win_start = (c0 % cpw == 0)
        fb_qk = [nl.ndarray((D, FB_POST, 2, D), dtype=bf16, buffer=nl.sbuf) for _ in range(KP)]
        fb_yv = [nl.ndarray((D, FB_POST, D), dtype=bf16, buffer=nl.sbuf) for _ in range(VP)]
        fbuf[b] = (fb_qk, fb_yv)
        accs = []
        for l in range(NTL):
            r0 = tile_rows[l]
            X = nl.ndarray((D, T_fb + KC - 1), dtype=bf16, buffer=nl.sbuf)
            if win_start:
                nisa.tensor_copy(dst=X[:, 0:KC - 1], src=win_pre[w][:, l, :], engine=vec)
                nisa.dma_copy(dst=X[:, KC - 1:T_fb + KC - 1],
                              src=yT.ap(pattern=[[T, D], [1, T_fb]], offset=r0 * T + c0 * D), dge_mode=st)
            else:
                nisa.dma_copy(dst=X,
                              src=yT.ap(pattern=[[T, D], [1, T_fb + KC - 1]], offset=r0 * T + c0 * D - (KC - 1)),
                              dge_mode=st)
            acc = nl.ndarray((D, T_fb), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=acc, op=nl.copy, data=X[:, 0:T_fb], scale=WC_p[:, l, 0:1])
            for j in range(1, KC):
                acc2 = nl.ndarray((D, T_fb), dtype=f32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=acc2, data=X[:, j:j + T_fb], op0=nl.multiply,
                                          operand0=WC_p[:, l, j:j + 1], op1=nl.add, operand1=acc)
                acc = acc2
            accs.append(acc.reshape((D, FB_POST, D)))
            if l % 2 == 1:
                yield
        ys = []
        for l in range(NTL):
            if l >= 2 * KP:
                nisa.activation(dst=fb_yv[l - 2 * KP], op=nl.silu, data=accs[l])
            else:
                y = nl.ndarray((D, FB_POST, D), dtype=bf16, buffer=nl.sbuf)
                nisa.activation(dst=y, op=nl.silu, data=accs[l])
                ys.append(y)
        yield
        for l in range(2 * KP):
            y = ys[l]
            sq = nl.ndarray((D, FB_POST, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=sq, op=nl.square, data=y)
            pst = nl.ndarray((D, FB_POST, 2), dtype=f32, buffer=nl.psum)
            for i in range(FB_POST):
                nisa.nc_matmul(dst=pst[:, i, :], stationary=sq[:, i, :], moving=onesb2)
            sst = nl.ndarray((D, FB_POST), dtype=f32, buffer=nl.sbuf)
            for i in range(FB_POST):
                if l < KP:
                    nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                       op1=nl.multiply, operand1=float(D), engine=vec)
                else:
                    nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                       engine=vec)
            rnt = nl.ndarray((D, FB_POST), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rnt, data=sst, op0=nl.rsqrt, operand0=0.0, engine=pool)
            prn = nl.ndarray((D, FB_POST, D), dtype=f32, buffer=nl.psum)
            for i in range(FB_POST):
                nisa.nc_matmul(dst=prn[:, i, :], stationary=rnt[:, i:i + 1].broadcast(1, D), moving=I32)
            nisa.tensor_tensor(dst=sq, data1=y, data2=prn, op=nl.multiply, engine=vec)
            nisa.tensor_copy(dst=fb_qk[l % KP][:, :, l // KP, :], src=sq, engine=vec)
            yield

    # ================= per-chunk prep (direct yT z load + cpw SSM skip + _emit_schur_v3)
    def prep(c, P):
        w = c // cpw
        if c % cpw == 0:
            SL = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=SL, src=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                                  scalar_offset=offs_lw[w], indirect_dim=0),
                          dge_mode=hw, engine=sp)
            fsl = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=fsl, op=nl.copy, data=SL, scale=CF[:, 0, w:w + 1])
            P["fsl"] = fsl
        zc = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=zc, src=yT.ap(pattern=[[T, D], [D * T, VP], [1, D]],
                                        offset=(off_z + h0 * D) * T + c * D), dge_mode=st)
        sz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=sz, op=nl.sigmoid, data=zc)
        wz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=wz, op=nl.copy, data=sz, scale=NW[:, 0:1])
        P["wz"] = wz

        ld = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            pg = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pg[:, r, :], stationary=col(0, kh * R + r, c).broadcast(1, D), moving=I32)
            for r in range(R):
                h = kh * R + r
                nisa.scalar_tensor_tensor(dst=ld[:, h, :], data=pg[:, r, :], op0=nl.subtract,
                                          operand0=col(0, h, c), op1=nl.add, operand1=NEGL)
        DTA = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=DTA, op=nl.exp, data=ld)
        yield

        fb_qk, fb_yv = fbuf[c // FB_POST]
        sub = c % FB_POST
        LsI_g, DT_g = [], []
        for kh in range(KP):
            hs = [kh * R + r for r in range(R)]
            kn_c = fb_qk[kh][:, sub, 1, :]
            DT = DTA[:, kh * R:(kh + 1) * R, :]
            DT_g.append(DT)
            pqk = nl.ndarray((D, 2, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pqk, stationary=kn_c, moving=fb_qk[kh][:, sub, :, :])
            LsI = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                ls = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ls, data=pqk[:, 1, :], op0=nl.multiply, operand0=col(1, h, c),
                                          op1=nl.multiply, operand1=strictb)
                nisa.tensor_tensor(dst=LsI[:, r, :], data1=ls, data2=Ib, op=nl.add, engine=pool)
            LsI_g.append(LsI)
            QKD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=QKD, data1=pqk[:, 0, :].expand_dim(1).broadcast(1, R), data2=DT,
                               op=nl.multiply, engine=vec)
            P[("QKD", kh)] = QKD
            yield
            pv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r, h in enumerate(hs):
                nisa.nc_transpose(dst=pv[:, r, :], data=fb_yv[h][:, sub, :], engine=tens)
            pk = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pk, data=kn_c, engine=tens)
            BV = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            KD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                nisa.activation(dst=BV[:, r, :], op=nl.copy, data=pv[:, r, :], scale=col(1, h, c))
                nisa.activation(dst=KD[:, r, :], op=nl.copy, data=pk, scale=col(3, h, c))
            P[("BV", kh)], P[("KD", kh)] = BV, KD
            yield

        yield from _emit_schur_v3(LsI_g, DT_g, Ib, MLb, M_OFF1, P, KP, R, schur_mode=schur_mode)

    # ================= serial chain + fused local-heads-first out_proj (hides sendrecv!)
    state = {}
    S0 = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=S0, value=0.0, engine=pool)
    state["S"] = S0

    def chain(c, P):
        Sp = state["S"]
        w = c // cpw
        if c % cpw == 0:
            Se = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=Se, data=Sp, op0=nl.multiply, operand0=CF[:, 1, w:w + 1], op1=nl.add,
                                      operand1=P["fsl"])
        else:
            Se = Sp
        So = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=So, op=nl.copy, data=Se)
        yield
        fb_qk, _ = fbuf[c // FB_POST]
        sub = c % FB_POST
        pks, pqs = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=a, stationary=fb_qk[kh][:, sub, 1, :], moving=So[:, kh * R:(kh + 1) * R, :])
            nisa.nc_matmul(dst=b, stationary=fb_qk[kh][:, sub, 0, :], moving=So[:, kh * R:(kh + 1) * R, :])
            pks.append(a)
            pqs.append(b)
        SeE = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=SeE[:, kh * R:(kh + 1) * R, :], data1=Se[:, kh * R:(kh + 1) * R, :],
                               data2=gcol_egl(kh, c), op=nl.multiply, engine=vec)
        yield
        BVEC, QS = [], []
        for kh in range(KP):
            bk = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bk, data1=pks[kh], data2=gcol_tm(2, kh, c), op=nl.multiply, engine=vec)
            bv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bv, data1=P[("BV", kh)], data2=bk, op=nl.subtract, engine=vec)
            BVEC.append(bv)
            qs = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            for r in range(R):
                nisa.activation(dst=qs[:, r, :], op=nl.copy, data=pqs[kh][:, r, :], scale=col(4, kh * R + r, c))
            QS.append(qs)
        yield
        pvn = []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("BT", kh)][:, r, :], moving=BVEC[kh][:, r, :])
            pvn.append(a)
        yield
        VN = []
        for kh in range(KP):
            vn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=vn, op=nl.copy, data=pvn[kh])
            VN.append(vn)
        yield
        po, pS = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("QKD", kh)][:, r, :], moving=VN[kh][:, r, :])
                nisa.nc_matmul(dst=b[:, r, :], stationary=P[("KD", kh)][:, r, :], moving=VN[kh][:, r, :])
            po.append(a)
            pS.append(b)
        yield
        Sn = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        OB = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=Sn[:, kh * R:(kh + 1) * R, :], data1=SeE[:, kh * R:(kh + 1) * R, :],
                               data2=pS[kh], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=OB[:, kh * R:(kh + 1) * R, :], data1=QS[kh], data2=po[kh], op=nl.add,
                               engine=vec)
        if c % cpw == cpw - 1:
            if sdt != f32:
                S_out = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=S_out, src=Sn, engine=vec)
                s_src = S_out
            else:
                s_src = Sn
            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                          scalar_offset=offs_sw[w], indirect_dim=0),
                          src=s_src, dge_mode=hw, engine=sp)
        state["S"] = Sn
        yield
        # Gated RMSNorm (GpSimd rsqrt avoids ScalarE table switch!)
        ss = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        for h in range(VP):
            junk = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation_reduce(dst=junk, op=nl.square, data=OB[:, h, :], reduce_op=nl.add,
                                   reduce_res=ss[:, h:h + 1])
        mse = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                           engine=vec)
        rs = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        OR = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=OR, data1=OB, data2=rs.expand_dim(2).broadcast(2, D), op=nl.multiply, engine=vec)
        # Single-transpose gated norm -> YO_T [D_f, VP, D_t] = OR^T * P["wz"] directly (-96 PE transposes/layer!)
        YO_T = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            por = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=por[:, r, :], data=OR[:, kh * R + r, :], engine=tens)
            nisa.tensor_tensor(dst=YO_T[:, kh * R:(kh + 1) * R, :], data1=por,
                               data2=P["wz"][:, kh * R:(kh + 1) * R, :], op=nl.multiply, engine=vec)

        if ablate == "no_outproj":
            y_sb = nl.ndarray((D, HO), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=y_sb, value=0.0)
            nisa.tensor_copy(dst=y_sb[:, 0:D], src=YO_T[:, 0, :], engine=vec)
            nisa.dma_copy(dst=y_out[c * D:(c + 1) * D, pid * HO:(pid + 1) * HO], src=y_sb, dge_mode=st)
        else:
            YO_peer = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
            nisa.sendrecv(src=YO_T, dst=YO_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            yield  # advance prep(c + 1) while sendrecv transfers YO_T -> YO_peer!
            py_out = [nl.ndarray((D, F), dtype=f32, buffer=nl.psum) for _, F in out_chunks]
            for h in range(VP):
                st_y = YO_T[:, h, :]
                for qi, (c0_, F) in enumerate(out_chunks):
                    nisa.nc_matmul(dst=py_out[qi], stationary=st_y, moving=WO[:, h, c0_:c0_ + F], accumulate=h > 0)
            for h in range(VP):
                st_y = YO_peer[:, h, :]
                for qi, (c0_, F) in enumerate(out_chunks):
                    nisa.nc_matmul(dst=py_out[qi], stationary=st_y, moving=WO[:, VP + h, c0_:c0_ + F], accumulate=True)
            y_sb = nl.ndarray((D, HO), dtype=bf16, buffer=nl.sbuf)
            for qi, (c0_, F) in enumerate(out_chunks):
                nisa.tensor_copy(dst=y_sb[:, c0_:c0_ + F], src=py_out[qi], engine=act if qi % 2 == 0 else vec)
            nisa.dma_copy(dst=y_out[c * D:(c + 1) * D, pid * HO:(pid + 1) * HO], src=y_sb, dge_mode=st)
        yield

    fgen = {}

    def drain(g):
        for _ in g:
            pass

    def ensure_front(blk):
        if blk not in fgen:
            fgen[blk] = front(blk)
        drain(fgen[blk])

    preps = [dict() for _ in range(NC)]
    gens = {}
    ensure_front(0)
    drain(prep(0, preps[0]))
    for c in range(NC):
        live = []
        for i in range(c + 1, min(NC, c + 1 + PIPE_DEPTH)):
            if i not in gens:
                ensure_front(i // FB_POST)
                gens[i] = prep(i, preps[i])
            live.append(gens[i])
        nxt = c // FB_POST + 1
        if nxt < nblk:
            if nxt not in fgen:
                fgen[nxt] = front(nxt)
            live.append(fgen[nxt])
        _interleave_steps(chain(c, preps[c]), live, PREP_PER_STEP)
        if (c + 1) in gens:
            drain(gens.pop(c + 1))
        preps[c] = None
        if c % FB_POST == FB_POST - 1 or c == NC - 1:
            fbuf.pop(c // FB_POST, None)
    return y_out, new_conv


# ==================================================================================================== 3. Full-in-kernel WY (ref)
def _wy_fused_v2(x, wi_qkvba, wi_z, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask, slots,
                 cpw=4, schur_mode="interleave", ablate=None):
    """Full in-kernel in_proj + conv + WY + out_proj (kept for ablation/reference against `_wy_post_v2`)."""
    T, H = x.shape
    NC = T // D
    W = NC // cpw
    HB = min(2, cpw)
    NHB = NC // HB
    T_hb = HB * D
    KH = H // D
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    VP = vmask.shape[0]
    HV = VP * nprog
    HO = H // nprog
    CT = wconv.shape[1]
    C3 = CT * D
    HK = (C3 - HV * D) // (2 * D)
    R = HV // HK
    KP = HK // nprog
    k0, h0 = pid * KP, pid * VP
    NTL = 2 * KP + VP
    off_v = 2 * HK * D
    tile_rows = [(k0 + i) * D for i in range(KP)] + [(HK + k0 + i) * D for i in range(KP)] + \
                [off_v + (h0 + i) * D for i in range(VP)]
    tile_idx = [r // D for r in tile_rows]
    tile_groups = [(0, KP), (KP, KP), (2 * KP, VP)]

    kernel_assert(nprog == 2 and T % D == 0 and NC % cpw == 0 and cpw % HB == 0 and H % (nprog * D) == 0
                  and HK > 0 and HV % HK == 0 and HK % nprog == 0 and VP <= BA_PAD,
                  f"gdn_prefill_fused_wy_v2 dims: T={T} H={H} HK={HK} HV={HV} cpw={cpw}")
    kernel_assert(tuple(wi_qkvba.shape) == (nprog, D, KH, NTL * D + 2 * BA_PAD)
                  and tuple(wi_z.shape) == (nprog, D, KH, VP * D)
                  and tuple(wo.shape) == (nprog, D, HV, HO)
                  and conv_rows.shape[1:] == (C3, KC - 1) and ssm_rows.shape[1] == HV * D * D
                  and tuple(vmask.shape) == (VP, NC, D) and tuple(cf.shape) == (D, 2, W)
                  and tuple(gaux.shape) == (nprog, VP, 2) and tuple(wconv.shape) == (D, CT, KC)
                  and tuple(nw.shape) == (D, 1) and tuple(masks.shape) == (D, NMASK, D)
                  and tuple(cmask.shape) == (NHB, KC - 1, T_hb + KC - 1) and tuple(slots.shape) == (1, 2 * W),
                  "gdn_prefill_fused_wy_v2 shapes mismatch")

    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    cdt, sdt = conv_rows.dtype, ssm_rows.dtype
    tens, vec, act, pool = nisa.engine.tensor, nisa.engine.vector, nisa.engine.scalar, nisa.engine.gpsimd
    sp = nisa.engine.sync
    hw, st = nisa.dge_mode.hwdge, nisa.dge_mode.none

    y_out = nl.ndarray((T, H), dtype=bf16, buffer=nl.shared_hbm)
    new_conv = nl.ndarray((W, C3, KC - 1), dtype=bf16, buffer=nl.shared_hbm)

    sl_sb = nl.ndarray((1, 2 * W), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sl_sb, src=slots, dge_mode=st)
    offs_lw, offs_sw = [], []
    for w in range(W):
        ol = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        os_ = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ol, src=sl_sb[0:1, w:w + 1], engine=pool)
        nisa.tensor_copy(dst=os_, src=sl_sb[0:1, W + w:W + w + 1], engine=pool)
        offs_lw.append(ol)
        offs_sw.append(os_)

    CF = nl.ndarray((D, 2, W), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=CF, src=cf, dge_mode=st)
    WC_p = nl.ndarray((D, NTL, KC), dtype=f32, buffer=nl.sbuf)
    for g0, gn in tile_groups:
        nisa.dma_copy(dst=WC_p[:, g0:g0 + gn, :], src=wconv[:, tile_idx[g0]:tile_idx[g0] + gn, :], dge_mode=st)

    CS_W = []
    for w in range(W):
        cs_b = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        if cdt == bf16:
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=cs_b[:, g0:g0 + gn, :],
                              src=conv_rows.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                               offset=tile_rows[g0] * (KC - 1), scalar_offset=offs_lw[w],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp)
        else:
            cs_raw = nl.ndarray((D, NTL, KC - 1), dtype=cdt, buffer=nl.sbuf)
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=cs_raw[:, g0:g0 + gn, :],
                              src=conv_rows.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                               offset=tile_rows[g0] * (KC - 1), scalar_offset=offs_lw[w],
                                               indirect_dim=0),
                              dge_mode=hw, engine=sp)
            nisa.tensor_copy(dst=cs_b, src=cs_raw, engine=vec)
        CS_W.append(cs_b)

    QK = [nl.ndarray((D, NC, 2, D), dtype=bf16, buffer=nl.sbuf) for _ in range(KP)]
    YV = [nl.ndarray((D, NC, D), dtype=bf16, buffer=nl.sbuf) for _ in range(VP)]
    B_CH = nl.ndarray((VP, NC, D), dtype=bf16, buffer=nl.sbuf)
    A_CH = nl.ndarray((VP, NC, D), dtype=bf16, buffer=nl.sbuf)
    Z_all = [nl.ndarray((D, NC, D), dtype=bf16, buffer=nl.sbuf) for _ in range(VP)]

    MK = nl.ndarray((D, NMASK, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=MK, src=masks, dge_mode=st)
    I32 = MK[:, M_I, :]

    if ablate == "no_inproj":
        for kh in range(KP):
            nisa.memset(dst=QK[kh], value=0.0)
        for h in range(VP):
            nisa.memset(dst=YV[h], value=0.0)
            nisa.memset(dst=Z_all[h], value=0.0)
        nisa.memset(dst=B_CH, value=0.0)
        nisa.memset(dst=A_CH, value=0.0)
        pt0 = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=pt0, value=0.0)
        for w in range(W):
            for g0, gn in tile_groups:
                nisa.dma_copy(dst=new_conv.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                              offset=(w * C3 + tile_rows[g0]) * (KC - 1)),
                              src=pt0[:, g0:g0 + gn, :], dge_mode=st)
    else:
        onesb2 = nl.ndarray((D, 2), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=onesb2, value=1.0)
        xr = nl.ndarray((D, H), dtype=bf16, buffer=nl.sbuf)
        xT_hb = nl.ndarray((D, KH, T_hb), dtype=bf16, buffer=nl.sbuf)
        WI_QKVBA = nl.ndarray((D, KH, NTL * D + 2 * BA_PAD), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=WI_QKVBA, src=wi_qkvba[pid], dge_mode=st)
        prev_taps = nl.ndarray((D, NTL, KC - 1), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=prev_taps, value=0.0)
        X_hb = nl.ndarray((D, T_hb + KC - 1), dtype=bf16, buffer=nl.sbuf)
        cmw = nl.ndarray((D, KC - 1, T_hb + KC - 1), dtype=bf16, buffer=nl.sbuf)
        tmp_c = nl.ndarray((D, T_hb + KC - 1), dtype=f32, buffer=nl.sbuf)
        acc_b = [nl.ndarray((D, T_hb), dtype=f32, buffer=nl.sbuf) for _ in range(2)]
        y_b = nl.ndarray((D, HB, D), dtype=bf16, buffer=nl.sbuf)
        sq_b = nl.ndarray((D, HB, D), dtype=bf16, buffer=nl.sbuf)
        tap_f = nl.ndarray((D, 1), dtype=f32, buffer=nl.sbuf)
        ba_tmp = nl.ndarray((BA_PAD, HB, D), dtype=bf16, buffer=nl.sbuf)
        b_off, a_off = NTL * D, NTL * D + BA_PAD

        for hb in range(NHB):
            c0 = hb * HB
            w = c0 // cpw
            nisa.dma_copy(dst=cmw,
                          src=cmask.ap(pattern=[[0, D], [T_hb + KC - 1, KC - 1], [1, T_hb + KC - 1]],
                                       offset=hb * (KC - 1) * (T_hb + KC - 1)),
                          dge_mode=st)
            for i in range(HB):
                r0 = (c0 + i) * D
                nisa.dma_copy(dst=xr, src=x[r0:r0 + D, 0:H], dge_mode=st)
                for k0_ in range(0, KH, 8):
                    n = min(8, KH - k0_)
                    pt = nl.ndarray((D, 8, D), dtype=bf16, buffer=nl.psum)
                    for jj in range(n):
                        nisa.nc_transpose(dst=pt[:, jj, :], data=xr[:, (k0_ + jj) * D:(k0_ + jj + 1) * D], engine=tens)
                    nisa.tensor_copy(dst=xT_hb[:, k0_:k0_ + n, i * D:(i + 1) * D], src=pt[:, 0:n, :], engine=act)
            if (c0 % cpw) == 0:
                pt_f = nl.ndarray((D, NTL, KC - 1), dtype=f32, buffer=nl.sbuf)
                cs_f = nl.ndarray((D, NTL, KC - 1), dtype=f32, buffer=nl.sbuf)
                nisa.activation(dst=pt_f, op=nl.copy, data=prev_taps, scale=CF[:, 1, w:w + 1])
                nisa.activation(dst=cs_f, op=nl.copy, data=CS_W[w], scale=CF[:, 0, w:w + 1])
                nisa.tensor_tensor(dst=prev_taps, data1=pt_f, data2=cs_f, op=nl.add, engine=vec)

            pb_a = nl.ndarray((BA_PAD, T_hb), dtype=f32, buffer=nl.psum)
            pa_a = nl.ndarray((BA_PAD, T_hb), dtype=f32, buffer=nl.psum)
            for k in range(KH):
                nisa.nc_matmul(dst=pb_a, stationary=WI_QKVBA[:, k, b_off:b_off + BA_PAD],
                               moving=xT_hb[:, k, :], accumulate=k > 0)
                nisa.nc_matmul(dst=pa_a, stationary=WI_QKVBA[:, k, a_off:a_off + BA_PAD],
                               moving=xT_hb[:, k, :], accumulate=k > 0)
            nisa.tensor_copy(dst=ba_tmp, src=pb_a.reshape((BA_PAD, HB, D)), engine=vec)
            nisa.tensor_copy(dst=B_CH[:, c0:c0 + HB, :], src=ba_tmp[0:VP, :, :], engine=vec)
            nisa.tensor_copy(dst=ba_tmp, src=pa_a.reshape((BA_PAD, HB, D)), engine=act)
            nisa.tensor_copy(dst=A_CH[:, c0:c0 + HB, :], src=ba_tmp[0:VP, :, :], engine=act)

            for l in range(NTL):
                py = nl.ndarray((D, T_hb), dtype=f32, buffer=nl.psum)
                for k in range(KH):
                    nisa.nc_matmul(dst=py, stationary=WI_QKVBA[:, k, l * D:(l + 1) * D],
                                   moving=xT_hb[:, k, :], accumulate=k > 0)
                nisa.tensor_copy(dst=X_hb[:, 0:KC - 1], src=prev_taps[:, l, :], engine=vec)
                nisa.tensor_copy(dst=X_hb[:, KC - 1:T_hb + KC - 1], src=py, engine=act)
                for t in range(KC - 1):
                    nisa.tensor_tensor(dst=tmp_c, data1=X_hb, data2=cmw[:, t, :], op=nl.multiply, engine=vec)
                    nisa.tensor_reduce(dst=tap_f, op=nl.add, data=tmp_c, axis=1)
                    nisa.tensor_copy(dst=prev_taps[:, l, t:t + 1], src=tap_f, engine=vec)
                nisa.activation(dst=acc_b[0], op=nl.copy, data=X_hb[:, 0:T_hb], scale=WC_p[:, l, 0:1])
                for j in range(1, KC):
                    nisa.scalar_tensor_tensor(dst=acc_b[j % 2], data=X_hb[:, j:j + T_hb], op0=nl.multiply,
                                              operand0=WC_p[:, l, j:j + 1], op1=nl.add, operand1=acc_b[(j - 1) % 2])
                acc_fin = acc_b[(KC - 1) % 2].reshape((D, HB, D))
                if l >= 2 * KP:
                    nisa.activation(dst=YV[l - 2 * KP][:, c0:c0 + HB, :], op=nl.silu, data=acc_fin)
                else:
                    nisa.activation(dst=y_b, op=nl.silu, data=acc_fin)
                    nisa.activation(dst=sq_b, op=nl.square, data=y_b)
                    pst = nl.ndarray((D, HB, 2), dtype=f32, buffer=nl.psum)
                    for i in range(HB):
                        nisa.nc_matmul(dst=pst[:, i, :], stationary=sq_b[:, i, :], moving=onesb2)
                    sst = nl.ndarray((D, HB), dtype=f32, buffer=nl.sbuf)
                    for i in range(HB):
                        if l < KP:
                            nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                               op1=nl.multiply, operand1=float(D), engine=vec)
                        else:
                            nisa.tensor_scalar(dst=sst[:, i:i + 1], data=pst[:, i, 0:1], op0=nl.add, operand0=EPS,
                                               engine=vec)
                    rnt = nl.ndarray((D, HB), dtype=f32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=rnt, data=sst, op0=nl.rsqrt, operand0=0.0, engine=pool)
                    prn = nl.ndarray((D, HB, D), dtype=f32, buffer=nl.psum)
                    for i in range(HB):
                        nisa.nc_matmul(dst=prn[:, i, :], stationary=rnt[:, i:i + 1].broadcast(1, D), moving=I32)
                    nisa.tensor_tensor(dst=sq_b, data1=y_b, data2=prn, op=nl.multiply, engine=vec)
                    nisa.tensor_copy(dst=QK[l % KP][:, c0:c0 + HB, l // KP, :], src=sq_b, engine=vec)
            if ((c0 + HB) % cpw) == 0:
                for g0, gn in tile_groups:
                    nisa.dma_copy(dst=new_conv.ap(pattern=[[KC - 1, D], [D * (KC - 1), gn], [1, KC - 1]],
                                                  offset=(w * C3 + tile_rows[g0]) * (KC - 1)),
                                  src=prev_taps[:, g0:g0 + gn, :], dge_mode=st)

        WI_Z = nl.ndarray((D, KH, VP * D), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=WI_Z, src=wi_z[pid], dge_mode=st)
        for hb in range(NHB):
            c0 = hb * HB
            for i in range(HB):
                r0 = (c0 + i) * D
                nisa.dma_copy(dst=xr, src=x[r0:r0 + D, 0:H], dge_mode=st)
                for k0_ in range(0, KH, 8):
                    n = min(8, KH - k0_)
                    pt = nl.ndarray((D, 8, D), dtype=bf16, buffer=nl.psum)
                    for jj in range(n):
                        nisa.nc_transpose(dst=pt[:, jj, :], data=xr[:, (k0_ + jj) * D:(k0_ + jj + 1) * D], engine=tens)
                    nisa.tensor_copy(dst=xT_hb[:, k0_:k0_ + n, i * D:(i + 1) * D], src=pt[:, 0:n, :], engine=act)
            for h in range(VP):
                pz = nl.ndarray((D, T_hb), dtype=f32, buffer=nl.psum)
                for k in range(KH):
                    nisa.nc_matmul(dst=pz, stationary=WI_Z[:, k, h * D:(h + 1) * D],
                                   moving=xT_hb[:, k, :], accumulate=k > 0)
                nisa.tensor_copy(dst=Z_all[h][:, c0:c0 + HB, :], src=pz.reshape((D, HB, D)), engine=act)

    VM = nl.ndarray((VP, NC, D), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=VM, src=vmask, dge_mode=st)
    GX = nl.ndarray((VP, 2), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=GX, src=gaux[pid], dge_mode=st)
    spl = nl.ndarray((VP, NC, D), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=spl, op=nl.softplus, data=A_CH, bias=GX[:, 0:1])
    gg = nl.ndarray((VP, NC, D), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=gg, data=spl, op0=nl.multiply, operand0=GX[:, 1:2], op1=nl.multiply, operand1=VM)
    RW_f = nl.ndarray((VP, NK, NC, D), dtype=f32, buffer=nl.sbuf)
    for c in range(NC):
        nisa.tensor_scalar_cumulative(dst=RW_f[:, 0, c, :], src=gg[:, c, :], op0=nl.multiply, op1=nl.add, imm0=1.0)
    sgb = nl.ndarray((VP, NC, D), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sgb, op=nl.sigmoid, data=B_CH)
    nisa.tensor_tensor(dst=RW_f[:, 1, :, :], data1=sgb, data2=VM, op=nl.multiply, engine=vec)
    nisa.activation(dst=RW_f[:, 4, :, :], op=nl.exp, data=RW_f[:, 0, :, :])
    nisa.tensor_tensor(dst=RW_f[:, 2, :, :], data1=RW_f[:, 1, :, :], data2=RW_f[:, 4, :, :], op=nl.multiply, engine=vec)
    for c in range(NC):
        nisa.activation(dst=RW_f[:, 3, c, :], op=nl.exp, data=RW_f[:, 0, c, :], scale=-1.0,
                        bias=RW_f[:, 0, c, D - 1:D])

    TM = nl.ndarray((D, NK, NC, VP), dtype=f32, buffer=nl.sbuf)
    for kind in range(NK):
        for c in range(NC):
            ptm = nl.ndarray((D, VP), dtype=f32, buffer=nl.psum)
            nisa.nc_transpose(dst=ptm, data=RW_f[:, kind, c, :], engine=tens)
            nisa.tensor_copy(dst=TM[:, kind, c, :], src=ptm, engine=vec)

    EGL = nl.ndarray((D, NC, VP), dtype=f32, buffer=nl.sbuf)
    pgl = nl.ndarray((D, NC * VP), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pgl, stationary=I32[:, D - 1:D].broadcast(1, D),
                   moving=TM[:, 0, :, :].reshape((D, NC * VP)))
    nisa.activation(dst=EGL.reshape((D, NC * VP)), op=nl.exp, data=pgl)

    def col(kind, h, c):
        return TM[:, kind, c, h:h + 1]

    def gcol(t, kh, c):
        return t[:, c, kh * R:(kh + 1) * R].expand_dim(2).broadcast(2, D)

    Ib = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=Ib, src=MK[:, M_I, :], engine=vec)
    strictb = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=strictb, src=MK[:, M_STRICT, :], engine=vec)
    MLb = nl.ndarray((D, len(LEVELS), D), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=MLb, src=MK[:, M_LVL:M_LVL + len(LEVELS), :], engine=pool)
    NEGL = MK[:, M_NEGL, :]
    M_OFF1 = None
    if schur_mode != "base":
        pm1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=pm1, data=MLb[:, 0, :], engine=tens)
        M_OFF1 = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=M_OFF1, src=pm1, engine=vec)
    NW = nl.ndarray((D, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=NW, src=nw, dge_mode=st)

    out_chunks = [(c0_, min(PSUM_FMAX, HO - c0_)) for c0_ in range(0, HO, PSUM_FMAX)]
    WO = None
    if ablate != "no_outproj":
        WO = nl.ndarray((D, HV, HO), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=WO, src=wo[pid], dge_mode=st)

    def prep(c, P):
        w = c // cpw
        if c % cpw == 0:
            SL = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
            nisa.dma_copy(dst=SL, src=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                                  scalar_offset=offs_lw[w], indirect_dim=0),
                          dge_mode=hw, engine=sp)
            fsl = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=fsl, op=nl.copy, data=SL, scale=CF[:, 0, w:w + 1])
            P["fsl"] = fsl
        sz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for h in range(VP):
            nisa.activation(dst=sz[:, h, :], op=nl.sigmoid, data=Z_all[h][:, c, :])
        wz = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=wz, op=nl.copy, data=sz, scale=NW[:, 0:1])
        P["wz"] = wz

        ld = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            pg = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=pg[:, r, :], stationary=col(0, kh * R + r, c).broadcast(1, D), moving=I32)
            for r in range(R):
                h = kh * R + r
                nisa.scalar_tensor_tensor(dst=ld[:, h, :], data=pg[:, r, :], op0=nl.subtract,
                                          operand0=col(0, h, c), op1=nl.add, operand1=NEGL)
        DTA = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=DTA, op=nl.exp, data=ld)
        yield
        LsI_g, DT_g = [], []
        for kh in range(KP):
            hs = [kh * R + r for r in range(R)]
            kn_c = QK[kh][:, c, 1, :]
            DT = DTA[:, kh * R:(kh + 1) * R, :]
            DT_g.append(DT)
            pqk = nl.ndarray((D, 2, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pqk, stationary=kn_c, moving=QK[kh][:, c, :, :])
            LsI = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                ls = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=ls, data=pqk[:, 1, :], op0=nl.multiply, operand0=col(1, h, c),
                                          op1=nl.multiply, operand1=strictb)
                nisa.tensor_tensor(dst=LsI[:, r, :], data1=ls, data2=Ib, op=nl.add, engine=pool)
            LsI_g.append(LsI)
            QKD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=QKD, data1=pqk[:, 0, :].expand_dim(1).broadcast(1, R), data2=DT,
                               op=nl.multiply, engine=vec)
            P[("QKD", kh)] = QKD
            yield
            pv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.psum)
            for r, h in enumerate(hs):
                nisa.nc_transpose(dst=pv[:, r, :], data=YV[h][:, c, :], engine=tens)
            pk = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=pk, data=kn_c, engine=tens)
            BV = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            KD = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            for r, h in enumerate(hs):
                nisa.activation(dst=BV[:, r, :], op=nl.copy, data=pv[:, r, :], scale=col(1, h, c))
                nisa.activation(dst=KD[:, r, :], op=nl.copy, data=pk, scale=col(3, h, c))
            P[("BV", kh)], P[("KD", kh)] = BV, KD
            yield
        yield from _emit_schur_v3(LsI_g, DT_g, Ib, MLb, M_OFF1, P, KP, R, schur_mode=schur_mode)

    state = {}
    S0 = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=S0, value=0.0, engine=pool)
    state["S"] = S0

    def chain(c, P):
        Sp = state["S"]
        w = c // cpw
        if c % cpw == 0:
            Se = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=Se, data=Sp, op0=nl.multiply, operand0=CF[:, 1, w:w + 1], op1=nl.add,
                                      operand1=P["fsl"])
        else:
            Se = Sp
        So = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        nisa.activation(dst=So, op=nl.copy, data=Se)
        yield
        pks, pqs = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=a, stationary=QK[kh][:, c, 1, :], moving=So[:, kh * R:(kh + 1) * R, :])
            nisa.nc_matmul(dst=b, stationary=QK[kh][:, c, 0, :], moving=So[:, kh * R:(kh + 1) * R, :])
            pks.append(a)
            pqs.append(b)
        SeE = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=SeE[:, kh * R:(kh + 1) * R, :], data1=Se[:, kh * R:(kh + 1) * R, :],
                               data2=gcol(EGL, kh, c), op=nl.multiply, engine=vec)
        yield
        BVEC, QS = [], []
        for kh in range(KP):
            bk = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bk, data1=pks[kh], data2=gcol(TM[:, 2, :, :], kh, c), op=nl.multiply, engine=vec)
            bv = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=bv, data1=P[("BV", kh)], data2=bk, op=nl.subtract, engine=vec)
            BVEC.append(bv)
            qs = nl.ndarray((D, R, D), dtype=f32, buffer=nl.sbuf)
            for r in range(R):
                nisa.activation(dst=qs[:, r, :], op=nl.copy, data=pqs[kh][:, r, :], scale=col(4, kh * R + r, c))
            QS.append(qs)
        yield
        pvn = []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("BT", kh)][:, r, :], moving=BVEC[kh][:, r, :])
            pvn.append(a)
        yield
        VN = []
        for kh in range(KP):
            vn = nl.ndarray((D, R, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation(dst=vn, op=nl.copy, data=pvn[kh])
            VN.append(vn)
        yield
        po, pS = [], []
        for kh in range(KP):
            a = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            b = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_matmul(dst=a[:, r, :], stationary=P[("QKD", kh)][:, r, :], moving=VN[kh][:, r, :])
                nisa.nc_matmul(dst=b[:, r, :], stationary=P[("KD", kh)][:, r, :], moving=VN[kh][:, r, :])
            po.append(a)
            pS.append(b)
        yield
        Sn = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        OB = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            nisa.tensor_tensor(dst=Sn[:, kh * R:(kh + 1) * R, :], data1=SeE[:, kh * R:(kh + 1) * R, :],
                               data2=pS[kh], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=OB[:, kh * R:(kh + 1) * R, :], data1=QS[kh], data2=po[kh], op=nl.add,
                               engine=vec)
        if c % cpw == cpw - 1:
            if sdt != f32:
                S_out = nl.ndarray((D, VP, D), dtype=sdt, buffer=nl.sbuf)
                nisa.tensor_copy(dst=S_out, src=Sn, engine=vec)
                s_src = S_out
            else:
                s_src = Sn
            nisa.dma_copy(dst=ssm_rows.ap(pattern=[[D, D], [D * D, VP], [1, D]], offset=h0 * D * D,
                                          scalar_offset=offs_sw[w], indirect_dim=0),
                          src=s_src, dge_mode=hw, engine=sp)
        state["S"] = Sn
        yield
        ss = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        for h in range(VP):
            junk = nl.ndarray((D, D), dtype=bf16, buffer=nl.sbuf)
            nisa.activation_reduce(dst=junk, op=nl.square, data=OB[:, h, :], reduce_op=nl.add,
                                   reduce_res=ss[:, h:h + 1])
        mse = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mse, data=ss, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                           engine=vec)
        rs = nl.ndarray((D, VP), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=rs, data=mse, op0=nl.rsqrt, operand0=0.0, engine=pool)
        OR = nl.ndarray((D, VP, D), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=OR, data1=OB, data2=rs.expand_dim(2).broadcast(2, D), op=nl.multiply, engine=vec)
        YO = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
        for kh in range(KP):
            pw = nl.ndarray((D, R, D), dtype=f32, buffer=nl.psum)
            for r in range(R):
                nisa.nc_transpose(dst=pw[:, r, :], data=P["wz"][:, kh * R + r, :], engine=tens)
            nisa.tensor_tensor(dst=YO[:, kh * R:(kh + 1) * R, :], data1=OR[:, kh * R:(kh + 1) * R, :], data2=pw,
                               op=nl.multiply, engine=vec)

        if ablate == "no_outproj":
            y_sb = nl.ndarray((D, HO), dtype=bf16, buffer=nl.sbuf)
            nisa.memset(dst=y_sb, value=0.0)
            nisa.tensor_copy(dst=y_sb[:, 0:D], src=YO[:, 0, :], engine=vec)
            nisa.dma_copy(dst=y_out[c * D:(c + 1) * D, pid * HO:(pid + 1) * HO], src=y_sb, dge_mode=st)
        else:
            YO_T = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
            for h in range(VP):
                pyt = nl.ndarray((D, D), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=pyt, data=YO[:, h, :], engine=tens)
                nisa.tensor_copy(dst=YO_T[:, h, :], src=pyt, engine=act)
            YO_peer = nl.ndarray((D, VP, D), dtype=bf16, buffer=nl.sbuf)
            nisa.sendrecv(src=YO_T, dst=YO_peer, send_to_rank=1 - pid, recv_from_rank=1 - pid, pipe_id=0)
            py_out = [nl.ndarray((D, F), dtype=f32, buffer=nl.psum) for _, F in out_chunks]
            for h in range(VP):
                st_y = YO_T[:, h, :]
                for qi, (c0_, F) in enumerate(out_chunks):
                    nisa.nc_matmul(dst=py_out[qi], stationary=st_y, moving=WO[:, h, c0_:c0_ + F], accumulate=h > 0)
            for h in range(VP):
                st_y = YO_peer[:, h, :]
                for qi, (c0_, F) in enumerate(out_chunks):
                    nisa.nc_matmul(dst=py_out[qi], stationary=st_y, moving=WO[:, VP + h, c0_:c0_ + F], accumulate=True)
            y_sb = nl.ndarray((D, HO), dtype=bf16, buffer=nl.sbuf)
            for qi, (c0_, F) in enumerate(out_chunks):
                nisa.tensor_copy(dst=y_sb[:, c0_:c0_ + F], src=py_out[qi], engine=act if qi % 2 == 0 else vec)
            nisa.dma_copy(dst=y_out[c * D:(c + 1) * D, pid * HO:(pid + 1) * HO], src=y_sb, dge_mode=st)
        yield

    preps = [dict() for _ in range(NC)]
    gens = {}
    for _ in prep(0, preps[0]):
        pass
    for c in range(NC):
        live = []
        for i in range(c + 1, min(NC, c + 1 + PIPE_DEPTH)):
            if i not in gens:
                gens[i] = prep(i, preps[i])
            live.append(gens[i])
        _interleave_steps(chain(c, preps[c]), live, PREP_PER_STEP)
        if (c + 1) in gens:
            for _ in gens.pop(c + 1):
                pass
        preps[c] = None
    return y_out, new_conv


# Distinct NEFF cache key per variant covering this file AND gdn_prefill_nki.py (B03 / j171).
def _src_tag() -> str:
    ops_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in ("gdn_prefill_v2_nki.py", "gdn_prefill_nki.py"):
        h.update((ops_dir / fname).read_bytes())
    return h.hexdigest()[:10]


SRC_TAG = _src_tag()


def _wy_v2_variant(name, **kw):
    def kern(yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows):
        return _wy_v2(yT, pre, vmask, cf, gaux, wconv, nw, masks, slots, orow, ssm_rows, **kw)

    kern.__name__ = kern.__qualname__ = f"gdn_prefill_wy_v2_{name}_{SRC_TAG}"
    return kern


def _wy_post_variant(name, **kw):
    def kern(yT, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask, slots):
        return _wy_post_v2(yT, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask, slots, **kw)

    kern.__name__ = kern.__qualname__ = f"gdn_prefill_post_wy_v2_{name}_{SRC_TAG}"
    return kern


def _wy_fused_variant(name, **kw):
    def kern(x, wi_qkvba, wi_z, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask, slots):
        return _wy_fused_v2(x, wi_qkvba, wi_z, wo, conv_rows, ssm_rows, vmask, cf, gaux, wconv, nw, masks, cmask,
                            slots, **kw)

    kern.__name__ = kern.__qualname__ = f"gdn_prefill_fused_wy_v2_{name}_{SRC_TAG}"
    return kern


WY_V2_SPECS = {
    "wy_v2_cpw1": dict(cpw=1, schur_mode="interleave"),
    "wy_v2_base_cpw4": dict(cpw=4, schur_mode="base"),
    "wy_v2_ilv_cpw4": dict(cpw=4, schur_mode="interleave"),
    "wy_v2_q64_cpw4": dict(cpw=4, schur_mode="quad64"),
    "wy_v2_q64tr_cpw4": dict(cpw=4, schur_mode="quad64_tr"),
    "wy_v2_cpw4": dict(cpw=4, schur_mode="interleave"),
    "wy_v2_cpw4_no_schur": dict(cpw=4, schur_mode="interleave", ablate="no_schur"),
    "wy_v2_cpw4_no_ssm_dma": dict(cpw=4, schur_mode="interleave", ablate="no_ssm_dma"),
}
WY_V2_VARIANTS = {n: _wy_v2_variant(n, **kw) for n, kw in WY_V2_SPECS.items()}

WY_POST_SPECS = {
    "wy_post_cpw1": dict(cpw=1, schur_mode="interleave"),
    "wy_post_base_cpw4": dict(cpw=4, schur_mode="base"),
    "wy_post_ilv_cpw4": dict(cpw=4, schur_mode="interleave"),
    "wy_post_q64_cpw4": dict(cpw=4, schur_mode="quad64"),
    "wy_post_q64tr_cpw4": dict(cpw=4, schur_mode="quad64_tr"),
    "wy_post_cpw4": dict(cpw=4, schur_mode="interleave"),
    "wy_post_ilv_no_outproj": dict(cpw=4, schur_mode="interleave", ablate="no_outproj"),
    "wy_post_cpw4_no_outproj": dict(cpw=4, schur_mode="interleave", ablate="no_outproj"),
}
WY_POST_VARIANTS = {n: _wy_post_variant(n, **kw) for n, kw in WY_POST_SPECS.items()}

WY_FUSED_SPECS = {
    "wy_fused_cpw1": dict(cpw=1, schur_mode="interleave"),
    "wy_fused_cpw4": dict(cpw=4, schur_mode="interleave"),
    "wy_fused_cpw4_no_inproj": dict(cpw=4, schur_mode="interleave", ablate="no_inproj"),
    "wy_fused_cpw4_no_outproj": dict(cpw=4, schur_mode="interleave", ablate="no_outproj"),
}
WY_FUSED_VARIANTS = {n: _wy_fused_variant(n, **kw) for n, kw in WY_FUSED_SPECS.items()}
