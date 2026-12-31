"""KDA (Kimi Delta Attention) op family for the GLM-5.3-Flash Neuron engine.

Mirrors `GLMReference.kda_block` (glmflash/reference/model.py) for one TP rank. Pure functions of device tensors
with static shapes, each traceable inside ONE `runtime.compile` region. See `kda.md` next to this file for
constraints, measured accuracy and timings.

Per rank (`Hl = 64 / tp` heads, `C = Hl * 128` channels per q/k/v):

    kda_prefill(x [T, 4096] bf16, w, conv [3, 3C] bf16, ssm [Hl, 128, 128] fp32, n_valid int32 0-d)
        -> (partial [T, 4096] fp32, new_conv [3, 3C] bf16, new_ssm [Hl, 128, 128] fp32)
    kda_decode(x [B, 4096] bf16, w, conv_pool [S, 3, 3C] bf16, ssm_pool [S, Hl, 128, 128] fp32, slots int32 [B])
        -> (partial [B, 4096] fp32, new_conv [B, 3, 3C] bf16, new_ssm [B, Hl, 128, 128] fp32)

`partial` is this rank's o_proj partial sum; the caller reduce-scatters (sums) it over the TP group. Round 13: the
partial is fp32, produced at the source (`.float()` directly after the o_proj F.linear: neuronx-cc keeps the GEMM output
fp32, Tick 10; on CPU F.linear rounds it to bf16 before the upcast), so the TP reduce-scatter sums fp32 partials and
`mhc.hc_post` rounds once to bf16 after the sum.

State layout (= reference `LayerState`, restricted to the rank's heads):
    conv [K-1=3, 3C]  bf16: the last 3 RAW (pre-conv) q|k|v projection outputs, oldest first (zeros at start);
                      channel order q heads | k heads | v heads of this rank.
    ssm  [Hl, 128(k), 128(v)] fp32.

Prefill padding: rows >= n_valid get g = 0 and beta = 0 (the recurrence is an exact identity on them) and the conv
state is the last 3 VALID inputs. Their output rows are finite junk the caller drops.

Prefill core (`kda_chunked`): chunk 64 WY form, all intra-chunk work batched over chunks, Python loop over the
T/64 chunks only (unrolled at trace time). The per-channel decay exp(G_i - G_j) inside a chunk can span exp(+-315)
(g >= -5 per token), so the pair matrices L = beta k k^T o decay and Q K^T o decay are built per 16-column
sub-block J with reference point r_J = first row of J: row factor exp(min(G_i - G_r, 0)) <= 1, column factor
exp(G_r - G_j) in [1, e^75]; for i >= j their product is the exact decay, so every pair matrix is 4 batched
matmuls with no overflow. (I + L)^-1 by recursive block doubling (Schur merge, 12 batched 64x64 matmuls); the
nilpotent power product (I - L)(I + L^2)...(I + L^32) is exact on paper but unstable on real data (kda.md).

Region structure (performance, not math): neuronx-cc 2.28 fuses the stages of the single region into very slow
schedules (10-30x cliffs), so the torch impl puts NKI HBM->HBM copies (`fusion_barrier`) between the stages, feeds
the core head-major, selects the conv state with a one-hot matmul instead of an index gather, and runs the whole
pipeline in unrolled token blocks of BLOCK_HT // Hl rows (1024 / 2048 / 4096 at tp 4 / 8 / 16). See kda.md.

Round 9: `kda_prefill` defaults to impl "nki" (no flag): the in-projection GEMM, conv + SiLU (with their "in" / "conv"
barriers), the one-hot conv state and o_proj stay torch; everything from the conv output to the o_proj input (l2norm,
gate, beta, the chunk-64 core, the gated RMSNorm) is ONE NKI kernel per token block (`kda_prefill_nki.py`, grid 2,
heads split by program, S in SBUF across the block). impl "torch" (the path above) stays as the named control.

Round 10: the numerical reference of impl "nki" is impl "torch" as neuronx-cc COMPILES it, not its source text. The
source rounds the gate GEMM products `F.linear(f_a, f_b)` and `F.linear(g_a, g_b)` to bf16 before `.float()`; the
compiled region keeps both fp32 (Tick 10: the device torch block matches the CPU math with fp32 gate products, state
rel 3.3e-6, not the bf16 one, 4.3e-4), and so does the kernel since round 10. On CPU impl "torch" keeps the source's
bf16 rounding: a CPU stand-in for the compiled block must keep the two products fp32 (the tests' fp32-gate variant).
The startup self-test compares the two impls on device (`glmflash.service.selftest`, kda_vs_torch).

Round 11: `kda_decode` takes the pools and the rows' slots (the caller keeps the `pool[slots] = new` writes) and
defaults to impl "nki" (no flag): the torch in-projection GEMM + "in" barrier (the same code as impl "torch", so both
blocks see the same bf16 `yin`), then ONE NKI kernel (`kda_decode_nki.kda_decode_tkg`, grid 2, heads split by program)
that reads each row's conv / ssm slot from the pools by scalar-offset DMAs and runs the conv, SiLU, l2norm, gate, beta,
the fp32 recurrence and the gated RMSNorm (the gate products kept fp32 like the compiled torch block), then the torch
o_proj. impl "torch" (the round-10 decode block, gathering `pool[slots]` inside) stays as the named control and the
self-test reference (kda_decode_vs_torch).

Plan 5 (round 19+): impl "nki" (still the default, no flag) runs `kda_prefill_nki.kda_prefill_tkg2`, round 10's math
software-pipelined across the 64-token chunks with fewer TensorE / no GpSimd-heavy instructions, and its torch front
drops the "conv" barrier (NKI_BARRIERS); round 10's kernel stays callable as impl "nki_r10" (the control, with its
barrier). Device, T 4096, tp 8, one layer: composed 5.90 -> 4.55 ms, kernel 3.69 -> 2.83 ms (kda.md "Plan 5").

Round 17: `kda_decode` impl "nki" (the default, no flag) is ONE fused NKI kernel per layer
(`kda_decode_fused_nki.kda_decode_fused_tkg`, grid 2, heads split by program): the in-projection from x (load-time
n-tile-major `w_in_t` / `w_b_t`, fp32 PSUM over the 32 k-tiles, one bf16 rounding of yin), round 11's conv / gate /
recurrence / gated RMSNorm, and the o_proj (load-time `o_proj_t`, fp32 PSUM over the program's heads); the two programs'
fp32 partials are summed in torch (fp32) before the TP reduce-scatter. The torch in-projection GEMM, its
`fusion_barrier`, the o_proj GEMM and the yin / z HBM round trips leave the decode path. Round 11's kernel stays callable
as impl "nki_r11" (bench); impl "torch" stays the named control; `kda_decode_from_yin` runs the torch block from a given
yin (the self-test reference, from the fused kernel's own yin).

Plan 22: `kda_prefill` defaults to impl "nki_fc" (no flag): the torch in-projection without its "in" barrier, then ONE
NKI front kernel per token block (`kda_front_nki.kda_front_tkg_cm`, channel-major: the causal conv + SiLU and the new
conv state), then impl "nki"'s core kernel and o_proj. Bitwise impl "nki" on device (j48, j50); impl "nki_f" (the
token-major front kernel) and impl "nki" (the torch front) stay named controls.
"""

from __future__ import annotations

import glob
import os

import torch
import torch.nn.functional as F

from .common import load

HEADS = 64
HEAD_DIM = 128
KCONV = 4
CHUNK = 64
SUB = 16
LOWER_BOUND = -5.0
EPS_NORM = 1e-5  # config rms_norm_eps (o_norm)
EPS_L2 = 1e-6
SCALE = HEAD_DIM ** -0.5

IMPLS = {
    "kda_prefill": {
        "nki": "kda_prefill(impl='nki', default from round 9 to plan 22; now the control of 'nki_f'): fused in-proj GEMM + NKI fusion barrier, fp32 "
               "conv/SiLU (plan 5: no barrier after it), one-hot conv-state select, then ONE NKI kernel per token "
               "block (plan 5: kda_prefill_nki.kda_prefill_tkg2, round 10's math software-pipelined across chunks; "
               "issue 18's 'bd' form kda_prefill_tkg2_bd is named only, impl 'nki2_bd': not served, see "
               "PREFILL_KERNEL; "
               "grid 2: l2norm, gate, beta, chunk-64 fp32 WY core with S in SBUF, gated RMSNorm -> bf16 o_proj input; "
               "the gate products f_b(f_a), g_b(g_a) fp32 since round 10, as the compiled torch path) and the o_proj "
               "GEMM (fp32 output since round 13); token blocks of BLOCK_HT // Hl rows",
        "nki_f": "kda_prefill(impl='nki_f', plan 22 (j48: bitwise impl 'nki', T 4096 block -0.29 ms); the control of 'nki_fc'): fused in-proj GEMM (no 'in' barrier), then ONE NKI front "
                 "kernel per token block (kda_front_nki.kda_front_tkg, grid 2, channels split by program: fp32 causal "
                 "conv in torch's tap order + SiLU over blocked tokens, R = T/128 per partition with a 3-row halo; the "
                 "new conv state by a scalar-offset read + exact one-hot select), then impl 'nki''s core kernel and "
                 "o_proj; token blocks of BLOCK_HT // Hl rows",
        "nki_fc": "kda_prefill(impl='nki_fc', default since plan 22 iteration 2 (j50: bitwise 'nki_f', T 4096 block -0.20 ms "
                  "more)): impl 'nki_f' with the channel-major front kernel "
                  "(kda_front_nki.kda_front_tkg_cm: bf16 TensorE transposes in, the taps as per-partition scalars, "
                  "ScalarE x0 w0 + VectorE scalar_tensor_tensor (x_j w_j) + acc in torch's order, fp32 transposes out, "
                  "SiLU on the way out of PSUM)",
        "torch": "kda_prefill(impl='torch', barrier=True; the control): fused in-proj GEMM (q|k|v|b|f_a|g_a) + "
                 "fp32 conv/SiLU/l2norm/gate + chunk-64 WY core (sub-block decay factorisation, (I+L)^-1 by Schur "
                 "block doubling, T/64-step unrolled state loop) + fp32 gated RMSNorm + o_proj; one region, NKI "
                 "fusion barriers between stages, head-major core I/O, one-hot conv-state select, token blocks of "
                 "BLOCK_HT // Hl rows; compiled, it keeps the gate products f_b(f_a), g_b(g_a) fp32 (the numerical "
                 "reference of impl 'nki'; on CPU F.linear rounds them to bf16)",
        "torch_nobarrier": "kda_prefill(impl='torch', barrier=False): same math, no barriers / blocks (compiler "
                           "cliffs, kda.md)",
    },
    "kda_decode": {
        "nki": "kda_decode(impl='nki', default since round 17): ONE fused NKI kernel per layer (kda_decode_fused_nki."
               "kda_decode_fused_tkg, grid 2: the in-projection from x over load-time n-tile-major weight tiles (fp32 "
               "PSUM over the 32 k-tiles, one bf16 rounding), round 11's slot reads / conv / gate / fp32 recurrence / "
               "gated RMSNorm, the o_proj over load-time o_proj^T tiles (fp32 PSUM over the program's heads)); the two "
               "programs' fp32 partials summed in torch; the caller writes the pools (index_put)",
        "nki_r17": "kda_decode(impl='nki_r17', round 17's fused kernel kda_decode_fused_nki.kda_decode_fused_tkg_r17, "
                   "kept for plan 9's bench and tests: same arguments, outputs and caller as impl 'nki')",
        "nki_r11": "kda_decode(impl='nki_r11', round 11's default, kept for the bench): torch in-projection GEMM + NKI "
                   "fusion barrier, then "
               "ONE NKI kernel per layer (kda_decode_nki.kda_decode_tkg, grid 2: the rows' conv / ssm slots read from "
               "the pools by scalar-offset HWDGE DMAs, fp32 conv + SiLU, l2norm, gate with the fp32 f_b(f_a) product, "
               "beta, the fp32 recurrence (S stationary for [k e^g; q e^g] S, fp32 outer product k u^T, one VectorE "
               "pass per state), gated RMSNorm with the fp32 g_b(g_a) product -> bf16 o_proj input, new conv / ssm "
               "as outputs) and the o_proj GEMM (fp32 output since round 13); the caller writes the pools (index_put)",
        "torch": "kda_decode(impl='torch', barrier=True; the control and the self-test reference): gathers "
                 "conv_pool[slots], ssm_pool[slots], then one recurrent step per row, [k e^g; q e^g] @ S (S read "
                 "once), NKI fusion barriers after the in-projection and around the recurrence; one region; compiled, "
                 "it keeps the gate products f_b(f_a), g_b(g_a) fp32 (on CPU F.linear rounds them to bf16)",
        "torch_nobarrier": "kda_decode(impl='torch', barrier=False)",
    },
}


# --------------------------------------------------------------------------------------------- weights


def shard_kda(ck, layer: int, rank: int, tp: int) -> dict:
    """One rank's KDA weights (CPU tensors) from `glmflash.reference.weights.Checkpoint`.

    Rank `rank` owns heads [rank*Hl, (rank+1)*Hl), Hl = 64 / tp. Keys:
      w_in   [3C + Hl + 256, 4096] bf16  rows: q_proj | k_proj | v_proj (rank's heads) | b_proj (rank's heads) |
                                         f_a_proj (replicated, 128) | g_a_proj (replicated, 128)
      f_b    [C, 128] bf16, g_b [C, 128] bf16 (rank's rows)
      conv   [4, 3C] fp32 depthwise kernels (tap-major: conv[j, c] = checkpoint weight[c, 0, j]), channels q | k | v
             of the rank's heads (bf16 values, exact in fp32)
      A_log  [Hl] fp32, dt_bias [C] fp32, o_norm [128] bf16
      o_proj [4096, C] bf16 (rank's input columns)
    Round 17 (Hl / 2 <= 4 heads per program, i.e. tp >= 8): + the fused decode kernel's load-time layouts
    (`decode_layouts`: w_in_t, w_b_t, conv_t, f_bT, g_bT, o_proj_t; exact copies, 38.4 MB per layer at tp 8).
    """
    assert HEADS % tp == 0 and 0 <= rank < tp
    Hl = HEADS // tp
    C = Hl * HEAD_DIM
    h0 = rank * Hl
    rows = slice(h0 * HEAD_DIM, h0 * HEAD_DIM + C)
    p = f"layers.{layer}.self_attn."
    qkv = [load(ck, p + f"{n}_proj.weight", rows=rows) for n in "qkv"]
    b = load(ck, p + "b_proj.weight", rows=slice(h0, h0 + Hl))
    fa = load(ck, p + "f_a_proj.weight")
    ga = load(ck, p + "g_a_proj.weight")
    conv = torch.cat([ck.raw(p + f"{n}_conv1d.weight")[rows].reshape(C, KCONV) for n in "qkv"], 0)
    w = {
        "w_in": torch.cat([*qkv, b, fa, ga], 0).to(torch.bfloat16).contiguous(),
        "f_b": load(ck, p + "f_b_proj.weight", rows=rows),
        "g_b": load(ck, p + "g_b_proj.weight", rows=rows),
        "conv": conv.t().float().contiguous(),
        "A_log": ck.raw(p + "A_log")[h0:h0 + Hl].float().contiguous(),
        "dt_bias": ck.raw(p + "dt_bias")[rows].float().contiguous(),
        "o_norm": ck.raw(p + "o_norm.weight").to(torch.bfloat16).contiguous(),
        "o_proj": load(ck, p + "o_proj.weight", cols=rows),
    }
    if Hl % DECODE_PROGS == 0 and Hl // DECODE_PROGS <= 4:  # round 17: the fused decode kernel's layouts
        w.update(decode_layouts(w))
        w["dec_aux"] = decode_aux_load(w, Hl)  # i15 plan 20: on the device when there is one (bitwise the head's)
    return w


DEC_AUX_ON_DEVICE = True  # i15 plan 20: `shard_kda` builds dec_aux on the neuron device when the runtime imports
_AUX_FN = {}


def decode_aux_load(w, Hl):
    """i15 plan 20: the decode kernels' load-time aux (`_decode_aux`) of a checkpoint shard. With the Neuron runtime
    importable: the same torch expression in a one-off compiled region on neuron:0 (the engine's device), read back
    to the CPU (exact), so the kernels get the very values the head computed in every decode region call (device job
    j44: the device's exp(A_log) differs from the CPU's in the last ulps on all 272 KDA layer x tp-8 shards, which moves
    the state ~6e-7 rel over 4 steps). On a CPU-only host, and under a device-free compile (NEURON_RT_FAKE_INSTANCE_TYPE
    set: `scripts/region_compile_gate.py`, whose regions see only shapes; j46: the device call segfaulted there):
    `_decode_aux` on the CPU. Integration plan 18: also on a host with the runtime importable but no Neuron device
    (no /dev/neuron*: the task image's CPU tests), where neuron:0 cannot be initialized."""
    if (DEC_AUX_ON_DEVICE and not os.environ.get("NEURON_RT_FAKE_INSTANCE_TYPE")
            and glob.glob("/dev/neuron[0-9]*")):
        try:
            from .. import runtime as rt
        except ImportError:  # CPU-only host (no libtorch_neuronx_lite)
            rt = None
        if rt is not None:
            f = _AUX_FN.get(Hl)
            if f is None:
                f = _AUX_FN[Hl] = rt.compile(lambda a, d, o: _decode_aux({"A_log": a, "dt_bias": d, "o_norm": o}, Hl))
            dev = rt.device(0)
            return f(w["A_log"].to(dev), w["dt_bias"].to(dev), w["o_norm"].to(dev)).cpu().contiguous()
    return _decode_aux(w, Hl)


def decode_tile_names(Hp: int) -> list:
    """The fused decode kernel's in-projection n-tiles of one program in stream order (= `kda_decode_fused_nki.
    tile_names`, which the kernel uses; a test checks they agree): "fa", "ga", then (h, s) for each head h and
    q | k | v s."""
    return ["fa", "ga"] + [(h, sg) for h in range(Hp) for sg in range(3)]


def decode_in_layout(w_in: torch.Tensor, Hl: int, nprog: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Round 17: the fused decode kernel's in-projection layouts of `w_in` [3C + Hl + 256, 4096] (exact copies: a row
    selection and a permutation of the BF16 values):
      w_in_t [nprog, NT, 128, 32 * 128] bf16, NT = 2 + 3 Hp n-tiles per program p (heads [p Hp, (p + 1) Hp), Hp = Hl /
             nprog) in the kernel's stream order: f_a, g_a, q | k | v of head 0, ..., of head Hp - 1; tile t's rows R
             [128 n, 4096] k-major: w_in_t[p, t, k, 128 kt + n] = R[n, 128 kt + k] (each partition's 32 k-tiles of the
             tile contiguous: 8 KiB)
      w_b_t  [nprog, 128, 32 * Hp] bf16: w_b_t[p, k, kt * Hp + h] = w_in[3C + p Hp + h, 128 kt + k] (the b rows)"""
    C = Hl * HEAD_DIM
    Hp = Hl // nprog
    H = w_in.shape[1]
    kt = H // 128

    def kmajor(R):  # [n, H] -> [128 k, kt * n]
        return R.reshape(R.shape[0], kt, 128).permute(2, 1, 0).reshape(128, kt * R.shape[0])

    tiles, bt = [], []
    for p in range(nprog):
        for nm in decode_tile_names(Hp):
            if nm == "fa":
                r0 = 3 * C + Hl
            elif nm == "ga":
                r0 = 3 * C + Hl + 128
            else:
                h, sg = nm
                r0 = sg * C + (p * Hp + h) * HEAD_DIM
            tiles.append(kmajor(w_in[r0:r0 + 128]))
        bt.append(kmajor(w_in[3 * C + p * Hp:3 * C + (p + 1) * Hp]))
    NT = len(decode_tile_names(Hp))
    w_in_t = torch.stack(tiles).reshape(nprog, NT, 128, kt * 128).to(torch.bfloat16).contiguous()
    return w_in_t, torch.stack(bt).to(torch.bfloat16).contiguous()


def decode_layouts(w: dict) -> dict:
    """Round 17: the fused decode kernel's load-time layouts of one rank's shard (exact copies of BF16 checkpoint
    tensors; the fp32 conv taps are bf16 values): w_in_t / w_b_t (`decode_in_layout`), conv_t [128, Hl, 12] fp32
    (conv_t[c, h, 3 t + s] = conv[t, s C + 128 h + c]), f_bT / g_bT [128 j, Hl, 128 c] bf16 (f_bT[j, h, c] = f_b[128 h +
    c, j]), o_proj_t [Hl, 128, 4096] bf16 (o_proj_t[h, c, o] = o_proj[o, 128 h + c]), dec_aux [128, 2 Hl + 1] fp32
    (i15 plan 20: `_decode_aux` once at load instead of in every decode region call; `shard_kda` replaces it by
    `decode_aux_load`'s device-built one). w_in / o_proj / f_b / g_b /
    conv stay (prefill, the torch control and round 11's kernel use them)."""
    Hl = heads_of(w)
    D = HEAD_DIM
    w_in_t, w_b_t = decode_in_layout(w["w_in"], Hl, DECODE_PROGS)
    return {
        "w_in_t": w_in_t,
        "w_b_t": w_b_t,
        "conv_t": w["conv"].reshape(KCONV, 3, Hl, D).permute(3, 2, 0, 1).reshape(D, Hl, KCONV * 3).contiguous(),
        "f_bT": w["f_b"].reshape(Hl, D, D).permute(2, 0, 1).contiguous(),
        "g_bT": w["g_b"].reshape(Hl, D, D).permute(2, 0, 1).contiguous(),
        "o_proj_t": w["o_proj"].reshape(w["o_proj"].shape[0], Hl, D).permute(1, 2, 0).contiguous(),
        "dec_aux": _decode_aux(w, Hl),  # i15 plan 20: the decode kernels' aux, once at load (shard_kda: on device)
    }


def heads_of(w: dict) -> int:
    return w["A_log"].shape[0]


# --------------------------------------------------------------------------------------------- nki plumbing


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def _make_hbm_copy():
    try:
        import nki
        import nki.isa as nisa
        import nki.language as nl
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    except ImportError:  # CPU-only host
        return None

    @nki.jit
    def kda_hbm_copy(src):
        out = nl.ndarray(src.shape, dtype=src.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=src)
        return out

    return wrap_nki(kda_hbm_copy)


_HBM_COPY = _make_hbm_copy()  # built at import time: defining an nki.jit kernel while dynamo traces fails


# impl "nki" (and the NKI-front impls' core) serves plan 5's `kda_prefill_tkg2`. Issue 18's faster
# `kda_prefill_tkg2_bd` (impl "nki2_bd": -11 to -13 % kernel time) is not served: bitwise tkg2 in its kernel-alone
# device runs, it changed the served model's output on the 8k1k C32 isolation probe (request 5 lost its passkey;
# tkg2 restores it), kda.md "Issue 18"
PREFILL_KERNEL = "kda_prefill_tkg2"


def _make_prefill_kernel(name: str = PREFILL_KERNEL):
    """A prefill kernel of `kda_prefill_nki` (default: impl "nki"'s, PREFILL_KERNEL) as a `wrap_nki` caller, built at
    import time; None on a CPU-only host without nki / nkilib / libtorch_neuronx_lite (impl "nki" then raises: no
    fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import kda_prefill_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(kda_prefill_nki, name)))


_PREFILL_K = _make_prefill_kernel()


def _make_front_kernel(name: str):
    """Plan 22: a prefill front kernel of `kda_front_nki` (causal conv + SiLU + new conv state) as a `wrap_nki` caller,
    built at import time; None on a CPU-only host without nki (the impl then raises)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import kda_front_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(kda_front_nki, name)))


# plan 22: impl -> (front kernel, token alignment, minimum T): "nki_f" blocked token-major, "nki_fc" channel-major
FRONT_KERNELS = {"nki_f": ("kda_front_tkg", 128, 384), "nki_fc": ("kda_front_tkg_cm", 1024, 1024)}
_FRONT_KS = {impl: _make_front_kernel(spec[0]) for impl, spec in FRONT_KERNELS.items()}
# the other prefill kernels by impl name: round 10's kernel (the retained control, with its "conv" barrier) and plan 5's
# bench variants (same contract as impl "nki")
PREFILL_KERNEL_NAMES = {"nki_r10": "kda_prefill_tkg", "nki2_hi_pair": "kda_prefill_tkg2_hi_pair",
                        "nki2_vs": "kda_prefill_tkg2_vs", "nki3": "kda_prefill_tkg3",
                        "nki2_as": "kda_prefill_tkg2",  # impl "nki"'s kernel (PREFILL_KERNEL) by name
                        "nki2_s16": "kda_prefill_tkg2_s16",  # issue 18: stacked Schur rounds (bitwise; measured slower)
                        "nki2_bd": "kda_prefill_tkg2_bd"}  # issue 18 (not served: see PREFILL_KERNEL)
CONV_IN_KERNEL = ("nki3",)  # impls whose kernel runs the causal conv + SiLU itself (kda_prefill_tkg3's arguments)
_PREFILL_KS = {impl: _make_prefill_kernel(n) for impl, n in PREFILL_KERNEL_NAMES.items()}
PREFILL_PROGS = 2  # LNC2 grid: program p owns heads [p * Hl/2, (p + 1) * Hl/2)
PREFILL_IMPL = "nki_fc"  # kda_prefill's default (no env flag; plan 22: the channel-major NKI front, bitwise impl "nki",
#                         j48 / j50); "nki_f" (token-major front), "nki" (the torch front) and "torch" are named controls


def fusion_barrier(t: torch.Tensor) -> torch.Tensor:
    """Materialise `t` through a one-DMA NKI HBM->HBM copy (neuronx-cc cannot fuse across a custom call).
    Identity on CPU."""
    if _HBM_COPY is None or t.device.type != "neuron":
        return t
    return _HBM_COPY[_lnc()](t.contiguous())


# --------------------------------------------------------------------------------------------- pieces


def _l2norm(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + EPS_L2)


def _front(y, w, Hl):
    """Split the fused in-projection output y [..., 3C + Hl + 256] (bf16)."""
    C = Hl * HEAD_DIM
    qkv, b, fa, ga = torch.split(y, [3 * C, Hl, 128, 128], dim=-1)
    return qkv, b, fa, ga


def _gate_beta(b, fa, w, Hl):
    """g [..., Hl, 128] fp32 = -5 sigmoid(exp(A_log) (f_b(f_a) + dt_bias)), beta [..., Hl] fp32."""
    lead = fa.shape[:-1]
    gp = F.linear(fa, w["f_b"]).float() + w["dt_bias"]
    gp = gp.reshape(*lead, Hl, HEAD_DIM)
    g = LOWER_BOUND * torch.sigmoid(torch.exp(w["A_log"]).reshape(Hl, 1) * gp)
    beta = torch.sigmoid(b.float())
    return g, beta


def _output(o, ga, w, Hl):
    """o [..., Hl, 128] fp32 -> RMSNormGated(o, o_norm, sigmoid(g_b(g_a))) -> o_proj partial [..., 4096] fp32.
    Round 13: the o_proj product is kept fp32 at the source (`.float()` directly after F.linear: neuronx-cc keeps the
    GEMM output fp32, Tick 10); the TP reduce-scatter sums the fp32 partials."""
    lead = o.shape[:-2]
    gate = F.linear(ga, w["g_b"]).float().reshape(*lead, Hl, HEAD_DIM)
    y = o * torch.rsqrt((o * o).mean(-1, keepdim=True) + EPS_NORM) * w["o_norm"].float() * torch.sigmoid(gate)
    return F.linear(y.reshape(*lead, Hl * HEAD_DIM).to(w["o_proj"].dtype), w["o_proj"]).float()  # bf16 GEMM, fp32 out


def unit_lower_inverse_product(L: torch.Tensor) -> torch.Tensor:
    """(I + L)^-1 = sum_p (-L)^p = prod_k (I + (-L)^(2^k)) for strictly-lower L [..., C, C] (C <= 64, 6 factors).
    Exact in exact arithmetic but NUMERICALLY UNSTABLE on real data (powers of L grow and cancel): layer 0 head 19
    ssm rel err 1.76 in fp32 on CPU. Kept for reference only; see kda.md."""
    C = L.shape[-1]
    eye = torch.eye(C, device=L.device, dtype=L.dtype)
    N = -L
    P = eye + N
    for _ in range(1, C.bit_length() - 1):  # C = 64 -> N^2 .. N^32
        N = N @ N
        P = P @ (eye + N)
    return P


def unit_lower_inverse(L: torch.Tensor) -> torch.Tensor:
    """(I + L)^-1 for strictly-lower L [..., C, C], C a power of two: recursive block doubling (Schur merge).
    With Inv block-diagonal at block size bs, inv([[P, 0], [R, Q]]) = [[P^-1, 0], [-Q^-1 R P^-1, Q^-1]], i.e.
    Inv <- Inv - Inv (L o Off_bs) Inv. Exact closed form, 2 log2(C) batched matmuls, no powers of L (as stable as
    forward substitution)."""
    C = L.shape[-1]
    r = torch.arange(C, device=L.device)
    inv = (r[:, None] == r[None, :]).to(L.dtype) + torch.zeros_like(L)
    bs = 1
    while bs < C:
        off = ((r[:, None] // (2 * bs)) == (r[None, :] // (2 * bs))) & ((r[:, None] % (2 * bs)) >= bs) \
            & ((r[None, :] % (2 * bs)) < bs)
        inv = inv - inv @ torch.where(off, L, 0.0) @ inv
        bs *= 2
    return inv


def kda_chunked(q, k, v, g, beta, S, chunk: int = CHUNK, head_major: bool = False, split: bool = False):
    """Chunked KDA core. q (already scaled), k (l2-normed), v, g: [T, H, D] fp32; beta [T, H] fp32;
    S [H, D, D] fp32. T must be a multiple of `chunk`. Returns (o [T, H, D] fp32, S [H, D, D] fp32).
    head_major: q, k, v, g are [H, T, D], beta [H, T] and o is returned as [H, T, D].
    split: fusion barriers between the batched intra-chunk phase and the sequential state loop."""
    if head_major:
        H, T, D = q.shape
    else:
        T, H, D = q.shape
    n = T // chunk
    assert n * chunk == T, (T, chunk)
    nb = chunk // SUB
    if head_major:
        tr = lambda t: t.reshape(H, n, chunk, D)  # noqa: E731
        bc = beta.reshape(H, n, chunk, 1)
    else:
        tr = lambda t: t.permute(1, 0, 2).reshape(H, n, chunk, D)  # noqa: E731
        bc = beta.t().reshape(H, n, chunk, 1)
    q, k, v, g = tr(q), tr(k), tr(v), tr(g)
    G = torch.cumsum(g, dim=2)  # [H, n, C, D], <= 0, decreasing
    Gr = G[:, :, ::SUB]  # [H, n, nb, D] reference rows (first row of each 16-block)
    row_f = torch.exp(torch.clamp(G.unsqueeze(2) - Gr.unsqueeze(3), max=0.0))  # [H, n, nb, C, D] <= 1
    col_f = torch.exp(Gr.unsqueeze(3) - G.reshape(H, n, nb, SUB, D))  # [H, n, nb, SUB, D] in [1, e^75]
    kcol = (k.reshape(H, n, nb, SUB, D) * col_f).transpose(-1, -2)  # [H, n, nb, D, SUB]

    def pair(a):  # a [H, n, C, D] -> [H, n, C, C] with entry (i, j) = sum_d a_i k_j exp(G_i - G_j) (i >= j(blk))
        m = (a.unsqueeze(2) * row_f) @ kcol  # [H, n, nb, C, SUB]
        return m.permute(0, 1, 3, 2, 4).reshape(H, n, chunk, chunk)

    r = torch.arange(chunk, device=q.device)
    strict = r[:, None] > r[None, :]
    incl = r[:, None] >= r[None, :]
    L = torch.where(strict, pair(k * bc), 0.0)
    QK = torch.where(incl, pair(q), 0.0)
    Ainv = unit_lower_inverse(L)
    eG = torch.exp(G)
    U = Ainv @ (v * bc)
    W = Ainv @ (k * bc * eG)
    qg = q * eG
    Gl = G[:, :, -1:]  # [H, n, 1, D]
    kdT = (k * torch.exp(Gl - G)).transpose(-1, -2)  # [H, n, D, C]
    egl = torch.exp(Gl).transpose(-1, -2)  # [H, n, D, 1]
    if split:
        U, W, QK, qg, kdT, egl = (fusion_barrier(t.contiguous()) for t in (U, W, QK, qg, kdT, egl))
    outs = []
    for i in range(n):
        vn = U[:, i] - W[:, i] @ S
        outs.append(qg[:, i] @ S + QK[:, i] @ vn)
        S = egl[:, i] * S + kdT[:, i] @ vn
    o = torch.stack(outs, 1).reshape(H, T, D)
    return (o if head_major else o.permute(1, 0, 2)), S


# --------------------------------------------------------------------------------------------- whole block


PREFILL_BARRIERS = ("in", "conv", "core", "hm", "onehot", "blk")
BLOCK_HT = 16384  # "blk": max Hl x tokens per unrolled block of the whole pipeline (see kda.md)


def _in_conv(x, w, conv, nv, bars):
    """The torch front of a token block (both impls): the fused in-projection, the causal depthwise conv (fp32) +
    SiLU over [state; x] and the new conv state (the last 3 valid raw inputs). Returns (yin [T, 3C + Hl + 256] bf16,
    y [T, 3C] fp32, new_conv [3, 3C])."""
    T = x.shape[0]
    yin = F.linear(x, w["w_in"])
    if "in" in bars:
        yin = fusion_barrier(yin)
    qkv = yin[:, :w["conv"].shape[1]]
    full = torch.cat([conv.to(qkv.dtype), qkv], 0)  # [3 + T, 3C] bf16
    wc = w["conv"]
    acc = wc[0] * full[0:T].float()
    for j in range(1, KCONV):
        acc = acc + wc[j] * full[j:j + T].float()
    y = F.silu(acc)
    if "conv" in bars:
        y = fusion_barrier(y)
    if "onehot" in bars:
        # last 3 valid inputs as a one-hot [3, 3+T] x [3+T, 3C] matmul (exact: one non-zero term per output)
        pos = torch.arange(T + KCONV - 1, device=x.device, dtype=torch.int64)
        want = torch.arange(KCONV - 1, device=x.device, dtype=torch.int64)[:, None] + nv
        sel = (pos[None, :] == want).to(full.dtype)
        new_conv = (sel @ full).to(conv.dtype)
    else:
        new_conv = full[torch.arange(KCONV - 1, device=x.device, dtype=torch.int64) + nv]  # last 3 valid inputs
    return yin, y, new_conv


def _prefill_block(x, w, conv, ssm, nv, bars):
    """One token block of `kda_prefill` impl "torch": x [T, 4096], conv [3, 3C], ssm [Hl, D, D] fp32, nv [1] int64
    (rows of this block that are valid, 0..T). Returns (partial [T, 4096] fp32, new conv, new ssm)."""
    T = x.shape[0]
    Hl = ssm.shape[0]
    C = Hl * HEAD_DIM
    yin, y, new_conv = _in_conv(x, w, conv, nv, bars)
    _, b, fa, ga = _front(yin, w, Hl)
    q, k, v = (t.reshape(T, Hl, HEAD_DIM) for t in torch.split(y, C, dim=-1))
    q = _l2norm(q) * SCALE
    k = _l2norm(k)
    g, beta = _gate_beta(b, fa, w, Hl)
    valid = (torch.arange(T, device=x.device) < nv).to(torch.float32)
    g = g * valid[:, None, None]
    beta = beta * valid[:, None]
    Tp = (T + CHUNK - 1) // CHUNK * CHUNK
    if Tp != T:
        pad = lambda t: torch.cat([t, t.new_zeros(Tp - T, *t.shape[1:])], 0)  # noqa: E731
        q, k, v, g, beta = (pad(t) for t in (q, k, v, g, beta))
    hm = "hm" in bars
    if hm:  # head-major core I/O: the transposes happen outside the core, before the barriers
        q, k, v, g = (t.permute(1, 0, 2).contiguous() for t in (q, k, v, g))
        beta = beta.t().contiguous()
    if "core" in bars:
        q, k, v, g, beta = (fusion_barrier(t) for t in (q, k, v, g, beta))
    o, S = kda_chunked(q, k, v, g, beta, ssm.float(), head_major=hm, split="split" in bars)
    if "core" in bars:
        o = fusion_barrier(o.contiguous())
    if hm:
        o = o.permute(1, 0, 2)
    out = _output(o[:T], ga, w, Hl)
    return out, new_conv, S


# --------------------------------------------------------------------------------------------- NKI prefill (round 9)


# impl "nki": the torch front's barriers / one-hot / token blocks. Plan 5 dropped the "conv" barrier: the kernel's
# custom call already separates the conv from the core (job j10: -0.30 ms at T 4096, bitwise the same outputs)
NKI_BARRIERS = ("in", "onehot", "blk")
FRONT_IMPLS = ("nki_f", "nki_fc")  # plan 22: impls whose token blocks run an NKI front kernel (`_in_conv_nki`)
FRONT_BARRIERS = ("blk",)  # plan 22 (impl "nki_f"): the front kernel's custom call replaces the "in" barrier and
#                            its scalar-offset state read the one-hot
R10_BARRIERS = ("in", "conv", "onehot", "blk")  # impl "nki_r10" (round 10's kernel, the retained control)
_PREFILL_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_prefill_kernel)


def use_prefill_kernel(fn):
    """Route impl "nki" to `fn(y, yin, f_b, g_b, aux, ssm) -> (z [T, C] bf16, ssm [Hl, 128, 128] fp32)` (tests: a
    recording or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _PREFILL_OVERRIDE
    prev, _PREFILL_OVERRIDE = _PREFILL_OVERRIDE, fn
    return prev


def prefill_kernel_args(y, yin, w, ssm, nv):
    """The prefill kernel's inputs for one token block: y [T, 3C] fp32 (conv + SiLU), yin [T, 3C + Hl + 256] bf16,
    the shard `w`, ssm [Hl, 128, 128] fp32, nv the block's valid rows (int tensor, 1 element):

        y, yin   as given (T a multiple of 64: the caller pads)
        f_b, g_b [C, 128] bf16 (the shard's)
        aux      [128, 2 Hl + 129] fp32, every column replicated on the 128 partitions (the kernel needs no stride-0
                 partition DMA): [:, h] = dt_bias[h * 128 + p] (channel-major), [:, Hl + h] = exp(A_log[h]),
                 [:, 2 Hl + d] = o_norm[d], [:, 2 Hl + 128] = n_valid (as data: no runtime offset in the kernel)
        ssm      fp32
    """
    Hl = ssm.shape[0]
    D = HEAD_DIM
    dtb = w["dt_bias"].float().view(Hl, D).t()
    aex = torch.exp(w["A_log"].float()).view(1, Hl).expand(D, Hl)
    onm = w["o_norm"].float().view(1, D).expand(D, D)
    nvf = nv.to(torch.float32).reshape(1, 1).expand(D, 1)
    aux = torch.cat([dtb, aex, onm, nvf], 1).contiguous()
    return y.contiguous(), yin.contiguous(), w["f_b"], w["g_b"], aux, ssm.float().contiguous()


def conv_channel_major(w: dict) -> torch.Tensor:
    """The depthwise conv weights channel-major for the conv-in-kernel prefill: [128 ch, 4 tap, 3 (q|k|v), Hl] fp32,
    [ch, j, s, h] = w["conv"][j, s * C + h * 128 + ch] (an exact copy; load-time key "conv_cm" when present)."""
    if "conv_cm" in w:
        return w["conv_cm"]
    Hl = w["conv"].shape[1] // (3 * HEAD_DIM)
    return w["conv"].float().reshape(KCONV, 3, Hl, HEAD_DIM).permute(3, 0, 1, 2).contiguous()


def prefill_kernel_args3(yin, conv, w, ssm, nv):
    """kda_prefill_tkg3's inputs: (yin, the incoming conv state [3, 3C] bf16, conv_channel_major(w), f_b, g_b, aux,
    ssm) with aux as `prefill_kernel_args`."""
    _, _, fb, gb, aux, s32 = prefill_kernel_args(yin.new_zeros(0, 0), yin, w, ssm, nv)
    return yin.contiguous(), conv.to(torch.bfloat16).contiguous(), conv_channel_major(w), fb, gb, aux, s32


def _prefill_kernel(*args):
    if _PREFILL_OVERRIDE is not None:
        return _PREFILL_OVERRIDE(*args)
    if _PREFILL_K is None:
        raise RuntimeError("kda_prefill impl 'nki' needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _PREFILL_K[PREFILL_PROGS](*args)


def prefill_kernel(impl: str = "nki"):
    """The kernel caller of a prefill impl (bench: the kernel alone, `bench_kda --phase prefill_split`)."""
    if impl == "nki":
        return _prefill_kernel
    if impl in PREFILL_KERNEL_NAMES:
        def call(*args):
            if _PREFILL_OVERRIDE is not None and impl not in CONV_IN_KERNEL:
                return _PREFILL_OVERRIDE(*args)
            if _PREFILL_KS[impl] is None:
                raise RuntimeError(f"kda_prefill impl {impl!r} needs the NKI kernel (nki not importable)")
            return _PREFILL_KS[impl][PREFILL_PROGS](*args)
        return call
    raise ValueError(f"no prefill kernel for impl {impl!r}")




def front_kernel_args(yin, conv, w, nv):
    """The front kernel's inputs for one token block (plan 22): yin [T, 3C + Hl + 256] bf16 (T a multiple of 128),
    the incoming conv state [3, 3C] bf16, the taps w["conv"] [4, 3C] fp32, ctl [1, 1] int32 = max(nv - 3, 0) (the first
    yin row of the new state's scalar-offset read) and sel [6, 3] bf16, sel[k, i] = (k == min(nv, 3) + i)."""
    nv = nv.reshape(1).to(torch.int64)
    ctl = torch.clamp(nv - (KCONV - 1), min=0).to(torch.int32).reshape(1, 1)
    k = torch.arange(2 * (KCONV - 1), device=yin.device, dtype=torch.int64)[:, None]
    i = torch.arange(KCONV - 1, device=yin.device, dtype=torch.int64)[None, :]
    sel = (k == torch.clamp(nv, max=KCONV - 1) + i).to(torch.bfloat16)
    return yin.contiguous(), conv.to(torch.bfloat16).contiguous(), w["conv"].float().contiguous(), ctl, sel


def front_kernel(*args, impl: str = "nki_f"):
    """The front kernel caller of a front impl (bench: the kernel alone)."""
    if _FRONT_KS[impl] is None:
        raise RuntimeError("kda_prefill front kernel needs nki / libtorch_neuronx_lite (not importable)")
    return _FRONT_KS[impl][PREFILL_PROGS](*args)


def _in_conv_nki(x, w, conv, nv, impl: str = "nki_f"):
    """Plan 22: the front of a token block with the NKI front kernel: the torch in-projection (no "in" barrier: the
    kernel's custom call separates the GEMM), then the causal conv + SiLU (fp32, torch's tap order) and the new conv
    state (an exact select of the last 3 valid raw inputs) in one kernel. Same returns as `_in_conv`."""
    T = x.shape[0]
    yin = F.linear(x, w["w_in"])
    _, align, tmin = FRONT_KERNELS[impl]
    Tq = max(tmin, (T + align - 1) // align * align)
    yk = torch.cat([yin, yin.new_zeros(Tq - T, yin.shape[1])], 0) if Tq != T else yin  # rows >= T: never read for y
    y, new_conv = front_kernel(*front_kernel_args(yk, conv, w, nv), impl=impl)  # rows < T (causal) or the new state
    if Tq != T:
        y = y[:T]
    return yin, y, new_conv.to(conv.dtype)


def _prefill_block_nki(x, w, conv, ssm, nv, bars, kernel=None, front=None):
    """One token block of `kda_prefill` impl "nki": the torch front (`_in_conv`; `front`: plan 22's NKI front,
    `_in_conv_nki`), the NKI kernel from the conv output to the o_proj input (rows padded to a multiple of 64 for the
    kernel; padded rows are invalid: g = beta = 0) and the o_proj GEMM (its product kept fp32, round 13). Same contract
    as `_prefill_block`."""
    T = x.shape[0]
    yin, y, new_conv = _in_conv_nki(x, w, conv, nv, front) if front else _in_conv(x, w, conv, nv, bars)
    Tp = (T + CHUNK - 1) // CHUNK * CHUNK
    if Tp != T:
        y = torch.cat([y, y.new_zeros(Tp - T, y.shape[1])], 0)
        yin = torch.cat([yin, yin.new_zeros(Tp - T, yin.shape[1])], 0)
    z, S = (kernel or _prefill_kernel)(*prefill_kernel_args(y, yin, w, ssm, nv))
    out = F.linear(z[:T], w["o_proj"]).float()  # round 13: the fp32 o_proj partial (kept fp32 at the source)
    return out, new_conv, S


def _in_state(x, w, conv, nv, bars):
    """The torch front of a conv-in-kernel token block: the fused in-projection (+ "in" barrier) and the new conv state
    (the last 3 valid raw inputs, one-hot as `_in_conv`: bitwise the same state). Returns (yin, new_conv)."""
    T = x.shape[0]
    yin = F.linear(x, w["w_in"])
    if "in" in bars:
        yin = fusion_barrier(yin)
    qkv = yin[:, :w["conv"].shape[1]]
    full = torch.cat([conv.to(qkv.dtype), qkv], 0)  # [3 + T, 3C] bf16
    pos = torch.arange(T + KCONV - 1, device=x.device, dtype=torch.int64)
    want = torch.arange(KCONV - 1, device=x.device, dtype=torch.int64)[:, None] + nv
    sel = (pos[None, :] == want).to(full.dtype)
    return yin, (sel @ full).to(conv.dtype)


def _prefill_block_nki3(x, w, conv, ssm, nv, bars, kernel):
    """One token block with the conv in the kernel: `_in_state`, the kernel from the raw q | k | v projections and the
    incoming conv state to the o_proj input, the o_proj GEMM (fp32 product). Same contract as `_prefill_block`."""
    T = x.shape[0]
    yin, new_conv = _in_state(x, w, conv, nv, bars)
    Tp = (T + CHUNK - 1) // CHUNK * CHUNK
    if Tp != T:
        yin = torch.cat([yin, yin.new_zeros(Tp - T, yin.shape[1])], 0)
    z, S = kernel(*prefill_kernel_args3(yin, conv, w, ssm, nv))
    out = F.linear(z[:T], w["o_proj"]).float()
    return out, new_conv, S


def kda_prefill(x, w, conv, ssm, n_valid, barrier=True, impl=PREFILL_IMPL):
    """Whole KDA block for one sequence chunk on one TP rank (see module docstring for shapes).

    impl "nki" (default): `_prefill_block_nki` per token block (torch in-projection / conv / one-hot conv state /
    o_proj with NKI_BARRIERS, the NKI kernel in between); `barrier` must stay True.
    impl "torch" (the named control, today's path): `barrier` True = PREFILL_BARRIERS (impl "torch"), False = none
    (impl "torch_nobarrier": neuronx-cc fuses across the stages and hits 10-30x cliffs), or a tuple of option names.
    NKI fusion barriers: "in" (after the in-projection), "conv" (after conv + SiLU), "core" (chunk-core inputs and
    output), "split" (between the core's intra-chunk phase and its state loop). Layout/structure: "hm" head-major core
    I/O; "onehot" conv state by a one-hot matmul instead of an index gather; "blk" the whole pipeline in unrolled
    token blocks of BLOCK_HT // Hl rows (state handed from block to block through barriers)."""
    if impl == "nki":
        if barrier is not True:
            raise ValueError("kda_prefill impl 'nki' has a fixed barrier policy (NKI_BARRIERS); use impl='torch'")
        bars, block = NKI_BARRIERS, _prefill_block_nki
    elif impl in FRONT_KERNELS:  # plan 22: an NKI front kernel, then impl "nki"'s core kernel and o_proj
        if barrier is not True:
            raise ValueError(f"kda_prefill impl {impl!r} has a fixed barrier policy; use impl='torch'")
        bars = FRONT_BARRIERS

        def block(x, w, conv, ssm, nv, bars):
            return _prefill_block_nki(x, w, conv, ssm, nv, bars, front=impl)
    elif impl in PREFILL_KERNEL_NAMES:
        if barrier is not True:
            raise ValueError(f"kda_prefill impl {impl!r} has a fixed barrier policy; use impl='torch'")
        kern = prefill_kernel(impl)
        if impl in CONV_IN_KERNEL:
            bars = ("in", "blk")
            block = lambda x, w, conv, ssm, nv, bars: _prefill_block_nki3(x, w, conv, ssm, nv, bars, kern)  # noqa: E731
        else:
            bars = R10_BARRIERS if impl == "nki_r10" else NKI_BARRIERS
            def block(x, w, conv, ssm, nv, bars):
                return _prefill_block_nki(x, w, conv, ssm, nv, bars, kernel=kern)
    elif impl == "torch":
        bars, block = PREFILL_BARRIERS if barrier is True else (() if not barrier else tuple(barrier)), _prefill_block
    else:
        raise ValueError(f"kda_prefill impl {impl!r}: 'nki' (default) or 'torch'")
    T = x.shape[0]
    Hl = ssm.shape[0]
    nv = n_valid.reshape(1).to(torch.int64)
    tb = max(CHUNK, BLOCK_HT // Hl // CHUNK * CHUNK) if "blk" in bars else T
    if tb >= T:
        out, new_conv, S = block(x, w, conv, ssm, nv, bars)
        return out, new_conv.contiguous(), S.contiguous()
    outs, c, S = [], conv, ssm
    for t0 in range(0, T, tb):
        t1 = min(T, t0 + tb)
        nvb = torch.clamp(nv - t0, 0, t1 - t0)
        o, c, S = block(x[t0:t1], w, c, S, nvb, bars)
        outs.append(o)
        if t1 < T:
            c, S = fusion_barrier(c.contiguous()), fusion_barrier(S.contiguous())
    return torch.cat(outs, 0), c.contiguous(), S.contiguous()


def kda_prefill_reference(x, w, conv, ssm, n_valid):
    """Today's torch prefill math (impl "torch", barriers are identities off device) with every weight, input and
    state in fp32: the fp32 reference of the round-9 tests and the self-test (CPU tensors)."""
    w32 = {k: v.float() for k, v in w.items()}
    return kda_prefill(x.float(), w32, conv.float(), ssm.float(), n_valid, impl="torch")


def _decode_block_torch(x, w, conv, ssm, barrier: bool = True):
    """One recurrent KDA step for B independent rows on gathered states conv [B, 3, 3C], ssm [B, Hl, 128, 128] (the
    round-10 `kda_decode`, unchanged). `barrier` (default): NKI fusion barriers after the in-projection and around the
    recurrence (impl "torch"); barrier=False is impl "torch_nobarrier". Round 17: the step from yin on is
    `_decode_block_torch_yin` (the same ops in the same order)."""
    yin = F.linear(x, w["w_in"])
    if barrier:
        yin = fusion_barrier(yin)
    return _decode_block_torch_yin(yin, w, conv, ssm, barrier)


def _decode_block_torch_yin(yin, w, conv, ssm, barrier: bool = True):
    """The torch decode step from the in-projection output yin [B, 3C + Hl + 256] bf16 on (round 17: split out of
    `_decode_block_torch`, unchanged ops; the self-test reference runs it from the fused kernel's own yin)."""
    B = yin.shape[0]
    Hl = ssm.shape[1]
    C = Hl * HEAD_DIM
    qkv, b, fa, ga = _front(yin, w, Hl)
    full = torch.cat([conv.to(qkv.dtype), qkv.unsqueeze(1)], 1)  # [B, 4, 3C]
    wc = w["conv"]
    acc = wc[0] * full[:, 0].float()
    for j in range(1, KCONV):
        acc = acc + wc[j] * full[:, j].float()
    y = F.silu(acc)  # [B, 3C]
    new_conv = full[:, 1:]
    q, k, v = (t.reshape(B, Hl, HEAD_DIM) for t in torch.split(y, C, dim=-1))
    q = _l2norm(q) * SCALE
    k = _l2norm(k)
    g, beta = _gate_beta(b, fa, w, Hl)
    eg = torch.exp(g)  # [B, Hl, D]
    S = ssm.float()
    if barrier:
        q, k, v, eg, beta = (fusion_barrier(t.contiguous()) for t in (q, k, v, eg, beta))
    kqS = torch.stack([k * eg, q * eg], dim=-2) @ S  # [B, Hl, 2, D]
    u = (v - kqS[..., 0, :]) * beta.unsqueeze(-1)
    o = kqS[..., 1, :] + (q * k).sum(-1, keepdim=True) * u
    S = eg.unsqueeze(-1) * S + k.unsqueeze(-1) * u.unsqueeze(-2)
    if barrier:
        o = fusion_barrier(o.contiguous())
    return _output(o, ga, w, Hl), new_conv.contiguous(), S.contiguous()


# --------------------------------------------------------------------------------------------- NKI decode (round 11)


def _make_decode_kernel():
    """The round-11 decode kernel (`kda_decode_nki.kda_decode_tkg`) as a `wrap_nki` caller, built at import time; None
    on a CPU-only host without nki / nkilib / libtorch_neuronx_lite (impl "nki" then raises: no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kda_decode_nki import kda_decode_tkg
    except ImportError:
        return None
    return wrap_nki(nki.jit(kda_decode_tkg))


_DECODE_K = _make_decode_kernel()
DECODE_PROGS = 2  # LNC2 grid: program p owns heads [p * Hl/2, (p + 1) * Hl/2) of every row
DECODE_IMPL = "nki"  # kda_decode's default (no env flag); "torch" is the named control
DECODE_IN_PLACE = True  # plan 20: the engine's decode writes the pools from inside the kernel (`kda_decode_in_place`);
#                         False = plan 9's copy path (`kda_decode` + `pool[slots] = new`)
DECODE_IP_KERNEL = "ip_q"  # plan 7 (glm-gpu-01): the kernel `kda_decode_in_place` serves: "ip" (plan 8's stage B,
#                         `kda_decode_fused_tkg_ip`) or "ip_q" (plan 7: queue re-plan, bitwise "ip"; served since
#                         plan 10); read at trace
DECODE_IP_SMALL_B = 8  # issue 18: `kda_decode_in_place` serves DECODE_IP_SMALL_B_KERNEL instead of "ip_q" at B <= this
DECODE_IP_SMALL_B_KERNEL = "ip_n"  # (ip_q's HWDGE o_proj^T loads cost SP / ACT issue time 8 rows cannot hide: kernel
#                         B 8 127.2 vs 122.9 us (ip), phase 154.5 vs 152.5, j22); issue 18: stage B with one partial
#                         staging slot per o_proj chunk (`kda_decode_fused_tkg_ip_n`, bitwise ip / ip_q): device B 2 /
#                         4 / 8 98.8 / 106.8 / 118.8 us vs ip 107.5 / 115.7 / 121.4 vs ip_q 107.0 / - / 127.7 (B 16:
#                         153.7 vs ip_q 154.7 here, but j22 measured ip 14.9 us behind ip_q at 16: the switch stays at
#                         8); DECODE_IP_SMALL_B 0 = always "ip_q"
DECODE_BF16_MIN_B = int(os.environ.get("GLM_KDA_DECODE_BF16_MIN_B", "0"))  # issue 18 (opt-in, not bitwise): at
#                         B >= this (> 0) `kda_decode_in_place` serves "ip_q_bf" (ip_q with the recurrence's matmul
#                         operands in bf16, `kda_decode_fused_tkg_ip_q_bf`) instead of "ip_q"; 0 (default) = never.
#                         Suggested 16. Device (one LNC2 core, synthetic shard): B 16 / 32 140.9 / 297.6 us vs ip_q
#                         151.5 / 323.9; vs ip_q partial rel ~3e-3, state rel ~9e-4 / 2.3e-3 (inputs x1 / x10)
DECODE_IN_PLACE_TOL_BF16 = {"ssm": 6e-3, "partial": 1e-2}  # issue 18: the self-test's in-place bound of "ip_q_bf" vs
#                         the fp32 copy region; ~3x the device errors vs ip_q (synthetic shard, B 16 / 32, 32 chained
#                         steps; inputs x1: state rel <= 8.8e-4, partial rel <= 3.1e-3; x10, the self-test's scale:
#                         state rel <= 2.3e-3, partial rel <= 3.2e-3)
DECODE_IN_PLACE_TOL = {"ssm": 5e-8, "partial": 4e-4}  # plan 8 stage B (TensorE operand roles swapped): the
#                         self-test's in-place vs copy region bound (batch slots' state, partial; yin, the conv pool and
#                         the untouched slots stay bitwise); None = bitwise (stage A / plan 20: the same instructions)
_DECODE_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_decode_kernel)


def use_decode_kernel(fn):
    """Route impl "nki" of `kda_decode` to `fn(yin, conv_rows, ssm_rows, slots, convw, f_b, g_b, aux) -> (z [B, C] bf16,
    new_conv [B, 3, 3C] bf16, new_ssm [B, Hl, 128, 128] fp32)` (tests: a recording or faulty kernel); None restores the
    NKI kernel. Returns the previous override."""
    global _DECODE_OVERRIDE
    prev, _DECODE_OVERRIDE = _DECODE_OVERRIDE, fn
    return prev


def served_ip_kernel_name(B=None) -> str:
    """Issue 18: the in-place decode kernel `kda_decode_in_place` serves for B rows: DECODE_IP_KERNEL, except that the
    served "ip_q" falls back to DECODE_IP_SMALL_B_KERNEL at B <= DECODE_IP_SMALL_B (B None: DECODE_IP_KERNEL). An
    explicit probe arm or "ip" is served as named."""
    if DECODE_IP_KERNEL == "ip_q" and B is not None and DECODE_IP_SMALL_B and B <= DECODE_IP_SMALL_B:
        return DECODE_IP_SMALL_B_KERNEL
    if DECODE_IP_KERNEL == "ip_q" and B is not None and DECODE_BF16_MIN_B and B >= DECODE_BF16_MIN_B:
        return "ip_q_bf"  # issue 18 (opt-in): bf16 recurrence matmuls
    return DECODE_IP_KERNEL


def in_place_tol(B=None):
    """Issue 18: the self-test's in-place vs copy region bound for the kernel served at B: DECODE_IN_PLACE_TOL_BF16
    for "ip_q_bf" (bf16 recurrence matmuls), else DECODE_IN_PLACE_TOL."""
    return DECODE_IN_PLACE_TOL_BF16 if served_ip_kernel_name(B) == "ip_q_bf" else DECODE_IN_PLACE_TOL


def decode_kernel_args(yin, w, conv_pool, ssm_pool, slots):
    """The decode kernel's inputs: yin [B, 3C + Hl + 256] bf16 (the in-projection output), the pools viewed 2-D (no
    copy: the kernel reads each row's slot by a scalar-offset DMA), the slots clamped to [0, S - 1] as int32 [1, B] (the
    DMA bounds check is oob_mode error), and the shard's weights:

        conv_rows  conv_pool.view(S, 3 * 3C) bf16;  ssm_rows  ssm_pool.view(S, Hl * 128 * 128) fp32
        convw      w["conv"] [4, 3C] fp32;  f_b, g_b  [C, 128] bf16
        aux        [128, 2 Hl + 1] fp32 (no stride-0 partition DMA in the kernel): [:, h] = dt_bias[h * 128 + p]
                   (channel-major), [:, Hl + h] = exp(A_log[h]) (replicated), [:, 2 Hl] = o_norm[p] (channel-major)
    """
    S = conv_pool.shape[0]
    Hl = ssm_pool.shape[1]
    B = yin.shape[0]
    return (yin.contiguous(), conv_pool.view(S, -1), ssm_pool.view(S, -1), decode_slots(slots, S, B), w["conv"], w["f_b"],
            w["g_b"], decode_aux(w, Hl))


def decode_slots(slots, S: int, B: int, clamped: bool = False):
    """The kernels' slots [1, B] int32 clamped to [0, S - 1] (the DMA bounds check is oob_mode error); no cast when the
    caller's slots already are int32 (the engine's are). clamped (issue 18): the caller guarantees int32 slots in
    [0, S - 1] (the engine checks its slots on the host once per step, `engine.check_kda_slots`): no clamp (~4.7 us
    per KDA layer at B 8, kda.md plan 20 "glue0 without clamp")."""
    sl = slots.reshape(1, B)
    if clamped:
        if sl.dtype != torch.int32:
            raise TypeError(f"decode_slots(clamped=True) takes int32 slots, got {sl.dtype}")
        return sl.contiguous()
    if sl.dtype != torch.int32:
        sl = sl.to(torch.int32)
    return torch.clamp(sl, 0, S - 1).contiguous()


def decode_aux(w, Hl):
    """The decode kernels' aux: the shard's load-time w["dec_aux"] (i15 plan 20), else `_decode_aux` in the region."""
    aux = w.get("dec_aux")
    return _decode_aux(w, Hl) if aux is None else aux


def sum_parts(parts):
    """i15 plan 20: the rank's fp32 partial [B, 4096] = parts[0] + parts[1] of the fused kernel's [2, B, 4096] program
    partials, added on a [2, 128, B * 32] view (the same elementwise fp32 adds; neuronx-cc lowered the [B, 4096] form
    to 64 TensorE transposes + VectorE, j6)."""
    B = parts.shape[1]
    p = parts.reshape(2, 128, -1)
    return (p[0] + p[1]).reshape(B, -1)


def _decode_aux(w, Hl):
    """The decode kernels' aux [128, 2 Hl + 1] fp32 (round 11; computed in the region, exp on device):
    [:, h] = dt_bias[h * 128 + p], [:, Hl + h] = exp(A_log[h]), [:, 2 Hl] = o_norm[p]."""
    dtb = w["dt_bias"].float().view(Hl, HEAD_DIM).t()
    aex = torch.exp(w["A_log"].float()).view(1, Hl).expand(HEAD_DIM, Hl)
    onm = w["o_norm"].float().view(HEAD_DIM, 1)
    return torch.cat([dtb, aex, onm], 1).contiguous()


def _decode_kernel(*args):
    if _DECODE_OVERRIDE is not None:
        return _DECODE_OVERRIDE(*args)
    if _DECODE_K is None:
        raise RuntimeError("kda_decode impl 'nki' needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _DECODE_K[DECODE_PROGS](*args)


def _decode_block_nki(x, w, conv_pool, ssm_pool, slots):
    """impl "nki_r11" (round 11's default): the torch in-projection and its "in" barrier (the same code as
    `_decode_block_torch`), the kernel from the in-projection output to the o_proj input (it reads the rows' pool
    slots itself), the o_proj GEMM (its product kept fp32, round 13: the fp32 partial of the TP reduce-scatter)."""
    yin = fusion_barrier(F.linear(x, w["w_in"]))
    z, new_conv, new_ssm = _decode_kernel(*decode_kernel_args(yin, w, conv_pool, ssm_pool, slots))
    return F.linear(z, w["o_proj"]).float(), new_conv, new_ssm  # round 13: the fp32 o_proj partial


# --------------------------------------------------------------------------------------------- fused decode (round 17)


def _make_fused_decode_kernel():
    """The fused decode kernel (`kda_decode_fused_nki.kda_decode_fused_tkg`; round 17's, plan 9 iteration 2: its
    queues reordered) as a `wrap_nki` caller, built at import time; None on a CPU-only host without nki / nkilib /
    libtorch_neuronx_lite (impl "nki" then raises: no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kda_decode_fused_nki import kda_decode_fused_tkg
    except ImportError:
        return None
    return wrap_nki(nki.jit(kda_decode_fused_tkg))


def _make_fused_decode_kernel_r17():
    """Plan 9: round 17's fused decode kernel (`kda_decode_fused_nki.kda_decode_fused_tkg_r17`, impl "nki_r17", kept
    for the bench and the tests) as a `wrap_nki` caller; None without nki."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kda_decode_fused_nki import kda_decode_fused_tkg_r17
    except ImportError:
        return None
    return wrap_nki(nki.jit(kda_decode_fused_tkg_r17))


def _make_fused_decode_kernel_ip():
    """Plan 20: the in-place form of the fused kernel (`kda_decode_fused_nki.kda_decode_fused_tkg_ip`) as a `wrap_nki`
    caller; None without nki."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .kda_decode_fused_nki import kda_decode_fused_tkg_ip
    except ImportError:
        return None
    return wrap_nki(nki.jit(kda_decode_fused_tkg_ip))


def _make_fused_decode_kernel_ip_p20(name="kda_decode_fused_tkg_ip_p20"):
    """Plan 8: plan 20's in-place kernel (`kda_decode_fused_nki.kda_decode_fused_tkg_ip_p20`, impl "ip_p20", kept for
    the bench, the probe and the tests), or another in-place variant of the module by name, as a `wrap_nki` caller;
    None without nki."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import kda_decode_fused_nki as KF
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(KF, name)))


_FUSED_K = _make_fused_decode_kernel()
_FUSED_K_IP = _make_fused_decode_kernel_ip()  # plan 20: the engine's decode kernel (in place; plan 8: stage B)
_FUSED_K_IP_P20 = _make_fused_decode_kernel_ip_p20()  # plan 8: plan 20's in-place kernel, retained
_FUSED_K_IP_A = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_a")  # plan 8: stage A, retained (bitwise)
_FUSED_K_IP_Q = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_q")  # plan 7 (gpu): queue re-plan
_FUSED_K_IP_ARMS = {}  # plan 7 (gpu): the probe's arms (`kda_decode_fused_tkg_ip_q_*`), built on first use
_FUSED_K_IP_QBF = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_q_bf")  # issue 18: the opt-in bf16 kernel
_FUSED_K_IP_N = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_n")  # issue 18: the small-B kernel (built
#                         at import time: defining an nki.jit kernel while dynamo traces fails)


def ip_kernel(name: str):
    """Plan 7 (glm-gpu-01): the in-place decode kernel caller of `name`: "ip" (plan 8's stage B), "ip_q" (plan 7), a
    plan 7 probe arm "ip_q_<letters>" or (issue 18) "ip_n" (stage B + N: the small-B kernel)
    (`kda_decode_fused_nki.kda_decode_fused_tkg_<name>`, built once)."""
    if name == "ip":
        return _FUSED_K_IP
    if name == "ip_q":
        return _FUSED_K_IP_Q
    if name == "ip_n":
        return _FUSED_K_IP_N
    if name == "ip_q_bf":
        return _FUSED_K_IP_QBF
    if not name.startswith("ip_q_"):
        raise ValueError(f"no in-place decode kernel {name!r}")
    if name not in _FUSED_K_IP_ARMS:
        _FUSED_K_IP_ARMS[name] = _make_fused_decode_kernel_ip_p20(f"kda_decode_fused_tkg_{name}")
    return _FUSED_K_IP_ARMS[name]
_FUSED_K_R17 = _make_fused_decode_kernel_r17()  # plan 9: round 17's kernel, kept for the bench / tests
_FUSED_OVERRIDE = None  # test hook: a callable taking the fused kernel's arguments (see use_fused_decode_kernel)


def use_fused_decode_kernel(fn):
    """Route impl "nki" of `kda_decode` to `fn(x, w_in_t, w_b_t, conv_rows, ssm_rows, slots, conv_t, f_bT, g_bT, aux,
    o_proj_t) -> (part [2, B, 4096] fp32, new_conv [B, 3, 3C] bf16, new_ssm [B, Hl, 128, 128] fp32, yinx [B, Hl + 256]
    bf16)` (tests: a recording or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _FUSED_OVERRIDE
    prev, _FUSED_OVERRIDE = _FUSED_OVERRIDE, fn
    return prev


def decode_fused_args(x, w, conv_pool, ssm_pool, slots, clamped: bool = False):
    """The fused decode kernel's inputs: x [B, 4096] bf16 (the layer input rows), the shard's load-time layouts
    (`decode_layouts`), the pools viewed 2-D (no copy: the kernel reads each row's slot by a scalar-offset DMA), the
    slots clamped to [0, S - 1] as int32 [1, B] (the DMA bounds check is oob_mode error) and round 11's aux (i15 plan 20:
    the shard's load-time w["dec_aux"] when present). clamped (issue 18): see `decode_slots`."""
    S = conv_pool.shape[0]
    Hl = ssm_pool.shape[1]
    B = x.shape[0]
    return (x.contiguous(), w["w_in_t"], w["w_b_t"], conv_pool.view(S, -1), ssm_pool.view(S, -1),
            decode_slots(slots, S, B, clamped), w["conv_t"], w["f_bT"], w["g_bT"], decode_aux(w, Hl), w["o_proj_t"])


def _fused_decode_kernel(*args, retained: bool = False):
    if _FUSED_OVERRIDE is not None:
        return _FUSED_OVERRIDE(*args)
    k = _FUSED_K_R17 if retained else _FUSED_K
    if k is None:
        raise RuntimeError("kda_decode impl 'nki' needs the fused NKI kernel (nki / libtorch_neuronx_lite not "
                           "importable)")
    return k[DECODE_PROGS](*args)


def _decode_block_fused(x, w, conv_pool, ssm_pool, slots, with_yin: bool = False, retained: bool = False):
    """impl "nki" (round 17): the fused kernel from x to the programs' fp32 o_proj partials; their fp32 sum is the
    rank's partial of the TP reduce-scatter. with_yin (the self-test): + yin [B, 3C + Hl + 256] bf16 (q | k | v = the
    new conv state's last tap, then the kernel's b | f_a | g_a columns). retained (impl "nki_r17", plan 9's bench and
    tests): round 17's kernel `kda_decode_fused_tkg_r17` (same arguments and outputs)."""
    parts, new_conv, new_ssm, yinx = _fused_decode_kernel(*decode_fused_args(x, w, conv_pool, ssm_pool, slots),
                                                          retained=retained)
    if parts.shape[0] != 2:
        raise ValueError(f"the fused decode kernel returns one partial per program (2), got {tuple(parts.shape)}")
    partial = sum_parts(parts)  # fp32: heads [0, Hl/2) + heads [Hl/2, Hl)
    if with_yin:
        return partial, new_conv, new_ssm, torch.cat([new_conv[:, KCONV - 2], yinx], dim=1)
    return partial, new_conv, new_ssm


def kda_decode(x, w, conv_pool, ssm_pool, slots, impl=DECODE_IMPL, barrier: bool = True, with_yin: bool = False):
    """One recurrent KDA step for B independent rows, row b on slot `slots[b]` of the pools (see the module docstring
    for shapes). Returns (partial, new_conv, new_ssm) (+ yin with with_yin, impl "nki" only: the self-test); the caller
    writes `conv_pool[slots] = new_conv`, `ssm_pool[slots] = new_ssm`.

    impl "nki" (default since round 17): `_decode_block_fused` (one kernel from x to the fp32 partials; no torch
    in-projection, barrier, o_proj or gather); `barrier` must stay True. impl "nki_r11" (round 11's default, kept for
    the bench): `_decode_block_nki`. impl "torch" (the round-10 block, the named control): gathers `conv_pool[slots]`,
    `ssm_pool[slots]` and runs `_decode_block_torch` (`barrier` False = impl "torch_nobarrier")."""
    if impl in ("nki", "nki_r17", "nki_r11") and barrier is not True:
        raise ValueError(f"kda_decode impl {impl!r} has a fixed structure; use impl='torch' for barrier=False")
    if impl == "nki":
        return _decode_block_fused(x, w, conv_pool, ssm_pool, slots, with_yin)
    if impl == "nki_r17":
        return _decode_block_fused(x, w, conv_pool, ssm_pool, slots, with_yin, retained=True)
    if with_yin:
        raise ValueError("kda_decode with_yin=True is the fused kernel's (impl 'nki' / 'nki_r17')")
    if impl == "nki_r11":
        return _decode_block_nki(x, w, conv_pool, ssm_pool, slots)
    if impl == "torch":
        return _decode_block_torch(x, w, conv_pool[slots], ssm_pool[slots], barrier=barrier)
    raise ValueError(f"kda_decode impl {impl!r}: 'nki' (default), 'nki_r17', 'nki_r11' or 'torch'")


def kda_decode_in_place(x, w, conv_pool, ssm_pool, slots, with_yin: bool = False, retained: bool = False,
                        slots_clamped: bool = False):
    """Plan 20: one recurrent KDA step like `kda_decode` (impl "nki", same kernel math), the new conv / ssm state
    stored by the kernel straight into `conv_pool` / `ssm_pool` at `slots` (no `pool[slots] = new` copy). Returns the
    partial (+ yin [B, 3C + Hl + 256] bf16 with with_yin: the self-test). Bitwise the copy path's pools and partial
    (device jobs j90 / j93: every slot, two chained steps, isolation, padding rows on scratch slot 0).

    CONTRACT (consumed pools): the kernel mutates the pools behind torch's back (the lite backend gets no
    operand_output_aliases; its analysis logs `Mutated inputs: []`), so XLA treats them as unchanged inputs. A region
    calling this must not read `conv_pool` / `ssm_pool` after the call (it would be free to read the old values) and
    must not pass them on to anything else in the same region; the next region (the next layer / step) sees the new
    state. Rows must own distinct slots (padding rows share scratch slot 0: its contents are undefined).
    glmflash/neuron/tests/test_kda_decode_in_place.py checks the engine's and the self-test's regions for such reads.
    retained (plan 8, the bench / tests): True = plan 20's in-place kernel `kda_decode_fused_tkg_ip_p20`, "a" = plan
    8's stage A `kda_decode_fused_tkg_ip_a` (both bitwise the copy path), instead of the production stage B (batched
    heads: within DECODE_IN_PLACE_TOL of them; plan 7 (glm-gpu-01): DECODE_IP_KERNEL "ip_q" serves its queue re-plan,
    bitwise stage B; issue 18: "ip_n" at B <= DECODE_IP_SMALL_B, `served_ip_kernel_name`). slots_clamped (issue 18):
    the caller guarantees int32 slots in [0, S - 1] (`decode_slots`): the kernel gets them without a clamp."""
    if _FUSED_K_IP is None:
        raise RuntimeError("kda_decode_in_place needs the fused NKI kernel (nki / libtorch_neuronx_lite missing)")
    served = ip_kernel(served_ip_kernel_name(None if x is None else x.shape[0]))  # plan 7 (gpu) / issue 18
    k = {False: served, True: _FUSED_K_IP_P20, "a": _FUSED_K_IP_A}[retained]  # plan 8: "ip_p20" / "ip_a"
    parts, yq, yinx = k[DECODE_PROGS](*decode_fused_args(x, w, conv_pool, ssm_pool, slots, slots_clamped))
    partial = sum_parts(parts)  # fp32: heads [0, Hl/2) + heads [Hl/2, Hl), as `_decode_block_fused`
    if with_yin:
        return partial, torch.cat([yq, yinx], dim=1)
    return partial


_FUSED_K_IP_PAIR = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_q_pair")  # gpu-mtp plan 4: MTP verify
# issue 18: the chain kernels on stage B's own queues (`kda_decode_fused_tkg_ip_b_pair` / `_quad`; since the N fix
# with one partial staging slot per o_proj chunk), served at B <= CHAIN_SMALL_B (0: always the ip_q chains). Device
# (one LNC2 core, synthetic shard; outputs and both pools bitwise the ip_q chains over 4 chained steps), before N:
# quad B 4 / 8 / 16 116.6 / 149.7 / 193.7 us vs ip_q 126.6 / 147.6 / 185.4; pair B 4 / 8 113.0 / 146.8 vs 122.4 /
# 135.1; with N at B 4: quad 114.5, pair 110.8. B 4 is the solo verify's live block (uc-c1 plan 4: drows = n).
CHAIN_SMALL_B = 4
_FUSED_K_IP_B_CHAIN = {n: _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_b_" + {2: "pair", 4: "quad"}[n])
                       for n in (2, 4)}  # n -> caller (built at import time, as every served kernel)


def chain_kernel(n: int, B: int):
    """Issue 18: the in-place chain kernel caller for chains of n (2 / 4) rows over B rows: the ip_q pair / quad
    (`_FUSED_K_IP_PAIR` / `_FUSED_K_IP_QUAD`), or at B <= CHAIN_SMALL_B the stage B queue arms."""
    if CHAIN_SMALL_B and B <= CHAIN_SMALL_B:
        return _FUSED_K_IP_B_CHAIN[n]
    return {2: _FUSED_K_IP_PAIR, 4: _FUSED_K_IP_QUAD}[n]


def kda_decode_in_place_pair(x, w, conv_pool, ssm_pool, slots, slots_out, with_yin: bool = False,
                             slots_clamped: bool = False):
    """gpu-mtp plan 4 stage 3 (the C 128 MTP k = 1 verify): `kda_decode_in_place` in pair mode
    (`kda_decode_fused_nki.kda_decode_fused_tkg_ip_q_pair`): rows 2 i, 2 i + 1 are consecutive positions of one request
    read from slots[2 i] (== slots[2 i + 1], only read), row 2 i + 1 continuing from row 2 i's state and conv taps;
    row b's post-row state and taps go to slots_out[b] (distinct per row; row 2 i + 1's may be its pair's input slot:
    the MTP verify stores the accepted state in place (stage 3d), as the served in-place kernel does; padded pairs:
    scratch slot 0 in and out). Same consumed-pools contract as `kda_decode_in_place`. -> partial (+ yin with with_yin).
    slots_clamped (issue 18): slots and slots_out are int32 in range already (`decode_slots`)."""
    if _FUSED_K_IP_PAIR is None:
        raise RuntimeError("kda_decode_in_place_pair needs the fused NKI kernel (nki / libtorch_neuronx_lite missing)")
    S = conv_pool.shape[0]
    B = x.shape[0]
    args = decode_fused_args(x, w, conv_pool, ssm_pool, slots, slots_clamped)
    args = args[:6] + (decode_slots(slots_out, S, B, slots_clamped),) + args[6:]
    parts, yq, yinx = chain_kernel(2, B)[DECODE_PROGS](*args)
    partial = sum_parts(parts)
    if with_yin:
        return partial, torch.cat([yq, yinx], dim=1)
    return partial


_FUSED_K_IP_QUAD = _make_fused_decode_kernel_ip_p20("kda_decode_fused_tkg_ip_q_quad")  # c8-mtp plan 1: k = 3 verify


def kda_decode_in_place_chain(x, w, conv_pool, ssm_pool, slots, slots_out, n: int, with_yin: bool = False,
                              slots_clamped: bool = False):
    """c8-mtp plan 1: the MTP verify's KDA kernel for chains of n = k + 1 rows (n 2: `kda_decode_in_place_pair`, the
    k = 1 verify; n 4: `kda_decode_fused_nki.kda_decode_fused_tkg_ip_q_quad`, the k = 3 verify): rows n i .. n i + n - 1
    are consecutive positions of one request read from slots[n i] (the same slot for the chain, read once up front),
    each row continuing from the previous row's state and conv taps; row b's post-row state and taps go to
    slots_out[b] (distinct per row; the chain's last row's may be the input slot: stored in place). Same
    consumed-pools contract as `kda_decode_in_place`. -> partial (+ yin with with_yin). slots_clamped (issue 18):
    slots and slots_out are int32 in range already (`decode_slots`)."""
    if n == 2:
        return kda_decode_in_place_pair(x, w, conv_pool, ssm_pool, slots, slots_out, with_yin, slots_clamped)
    if n not in (3, 4):
        raise ValueError(f"kda_decode_in_place_chain: chains of 2, 3 or 4 rows, got {n}")
    if (_FUSED_K_IP_QUAD if n == 4 else _FUSED_K_IP_TRI) is None:
        raise RuntimeError("kda_decode_in_place_chain needs the fused NKI kernel (nki / libtorch_neuronx_lite missing)")
    S = conv_pool.shape[0]
    B = x.shape[0]
    args = decode_fused_args(x, w, conv_pool, ssm_pool, slots, slots_clamped)
    args = args[:6] + (decode_slots(slots_out, S, B, slots_clamped),) + args[6:]
    parts, yq, yinx = (chain_kernel(4, B) if n == 4 else _FUSED_K_IP_TRI)[DECODE_PROGS](*args)
    partial = sum_parts(parts)
    if with_yin:
        return partial, torch.cat([yq, yinx], dim=1)
    return partial


def kda_decode_from_yin(yin, w, conv_pool, ssm_pool, slots):
    """Round 17: the torch decode block (impl "torch": gathers `pool[slots]`, the "in" barrier on yin, the barriers
    around the recurrence) from a given in-projection output yin [B, 3C + Hl + 256] bf16 instead of its own GEMM: the
    self-test's reference for the fused kernel, run from the kernel's own yin (compiled, the gate products stay fp32)."""
    return _decode_block_torch_yin(fusion_barrier(yin), w, conv_pool[slots], ssm_pool[slots], barrier=True)


# glm-agentx-uc-c64 plan 14 (at the end of the file on purpose: a graph's compile-cache key covers its ops' source
# lines): chains of 3 rows, the MTP k = 2 verify (`kda_decode_tri_nki.kda_decode_fused_tkg_ip_q_tri`). Its kernel is
# built only for an engine at k 2 (`build_chain`, before any region is traced): every other engine registers the kernels
# it did before.
_FUSED_K_IP_TRI = None


def build_chain(k: int) -> None:
    """The engine's call at MTP k: build the chain-of-3 caller at k 2 (once; None without nki)."""
    global _FUSED_K_IP_TRI
    if k != 2 or _FUSED_K_IP_TRI is not None:
        return
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import kda_decode_tri_nki as KT
    except ImportError:
        return
    _FUSED_K_IP_TRI = wrap_nki(nki.jit(KT.kda_decode_fused_tkg_ip_q_tri))
