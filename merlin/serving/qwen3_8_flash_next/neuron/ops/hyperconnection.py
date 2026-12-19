"""Flash-Next hyper-connections on Trainium: grouped Gemma RMSNorm, HC mix, HC combine (see ops/hyperconnection.md).

Mirrors `flashnext/reference/ops/hyperconnection.py` (and `norms.grouped_gemma_rms_norm`). The residual state is
`streams [N, HC*H]` (HC=4 outer, H=2560 inner), N = tokens (prefill) or batch (decode); any leading dims work.

    xn    = per-stream GemmaRMSNorm(streams)           (statistics fp32, affine (1+w) over all HC*H channels)
    lora  = silu((xn @ down^T) / HC)                    down [R=320, HC*H]
    gate  = lora @ up^T                                 up   [HC*H, R]
    mixed = mean_s(sigmoid(gate_s) * xn_s)              -> [N, H]   (the block input)
    inj   = xn @ inject^T                               inject [HC, HC*H] (None for the final mixer)
    combine: streams_s + block_out * 2*sigmoid(inj_s / HC)

Device weight layout (`shard_hc_weights`, BF16):
    norm [HC*H], down [R, HC*H], up [HC*H, R], inject [HC, HC*H] | None,
    down_inject [R+HC, HC*H] | None  (down and inject stacked: one GEMM for impl "torch_cat").

Sharding: weights are REPLICATED on every rank (13 MB per module). The HC math is token-wise, so the cheap way to
split it is over tokens (sequence parallel): with a reduce-scatter (instead of an all-reduce) after the block and an
all-gather before the next block, each rank runs HC on N/tp tokens with no extra collective. Splitting the R=320 /
HC*H GEMM dims instead would need an all-reduce of [N, 324] plus an all-gather of the [N, HC*H] gate per module
(see ops/hyperconnection.md for the timing argument). The ops never communicate.

Implementations (IMPLS):
    "torch"     plain torch ops (neuronx-cc), separate down and inject GEMMs. Any N.
    "torch_cat" down and inject in one GEMM (weights stacked once in `shard_hc_weights`). Any N.
    "nki_fused" (opt-in) the fused HC kernels on `prep_nki` weights, every HC combine fused into the mix that
                consumes it (program.py; ops/hyperconnection.md): `hc_main_nki` (origin/main 51d52440's kernels,
                verbatim) on the "v2" weight layout. AGENTX_2CHIP and main's P/D profiles.
    "nki_fused_v3" the same fusion with `hc_nki`'s v3_st kernels (contiguous static DMA) on the "v3" layout: the
                200M P/D pools.
No nkilib kernel fits: the nkilib/vllm-neuron RMSNorm kernels (rmsnorm_residual_prefill, rmsnorm_quant,
rmsnorm_mx_prefill) take one gamma [1, H] per row; the HC norm needs a different (1+w) slice per stream (a [HC*H]
affine over 4 groups), and the rest of the module is two thin GEMMs plus elementwise math that neuronx-cc fuses.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

HC = 4
HIDDEN = 2560
RANK = 320
EPS = 1e-6
# the fused hc_mix impls and the `prep_nki` weight layout each one's kernels read (the kernel follows the layout:
# `nki_layout`)
NKI_LAYOUTS = {"nki_fused": "v2", "nki_fused_v3": "v3"}


# --------------------------------------------------------------------------------------------- sharding
def shard_hc_weights(weights: dict, rank: int = 0, size: int = 1, dtype=torch.bfloat16) -> dict:
    """Per-rank HC weights from the reference module weights (`_hc_weights(...)`: norm/down/up/inject).

    Replicated: every rank gets the full module (rank/size are accepted for the uniform family API and ignored).
    Collective for the caller: none; the op is token-wise. Under sequence parallelism each rank passes its own
    token slice of `streams` and the block output.
    """
    del rank, size
    w = {k: (v.to(dtype).contiguous() if v is not None else None) for k, v in weights.items()}
    w["down_inject"] = None
    if w.get("inject") is not None:
        w["down_inject"] = torch.cat([w["down"], w["inject"]], 0).contiguous()
    return w


def prep_nki(w: dict, nprog: int = 2, layout: str = "v2") -> dict:
    """Add the fused HC kernels' weight layouts to a `shard_hc_weights` dict (`NKI_LAYOUTS`; hc_nki.py docstring):
    - `layout="v2"` (hc_mix "nki_fused", main's layout and kernels): strided `nki_wd [P, 128, NCH*RP]` and zero-padded
      `nki_up [P, 128, KC*4*HH]`.
    - `layout="v3"` (hc_mix "nki_fused_v3"): 100% linear contiguous per-stream `nki_wd [P, HC, 128, JC*RP]` and
      unpadded `nki_up [P, R=320, 4*HH]` (-127 MB HBM/rank vs padded 384 rows, zero 2D HBM stride gaps on wd & up).
    `nki_w1 [P, 4*HH]` fp32 = 1 + norm per program. P = nprog (the LNC degree the kernel is launched with)."""
    if layout not in ("v2", "v3"):
        raise ValueError(f"prep_nki layout {layout!r}: expected 'v2' or 'v3'")
    norm, down, up, inj = w["norm"], w["down"], w["up"], w.get("inject")
    D = norm.shape[-1]
    H = D // HC
    HH = H // nprog
    JC = HH // 128
    if D != HC * H or H % (nprog * 128) or up.shape[-1] != 320 or (inj is not None and inj.shape[0] != HC):
        raise ValueError(f"hc_nki supports hc={HC}, hidden % {nprog * 128} == 0, lora rank 320, {HC} inject rows; "
                         f"got D={D}, up {tuple(up.shape)}, inject {None if inj is None else tuple(inj.shape)}")
    w1 = 1.0 + norm.float()
    wdf_f32 = down.float() if inj is None else torch.cat([down.float(), inj.float()], 0)  # [RP, D]
    RP = wdf_f32.shape[0]
    wdf_f32 = wdf_f32 * w1
    R = up.shape[-1]
    KC = -(-R // 128)
    w1k = w1.reshape(HC, nprog, HH).permute(1, 0, 2).reshape(nprog, HC * HH)
    out = dict(w)

    def _pack_wd(wdf_t):
        if layout == "v3":
            # [k, s, p, j, r] -> each (k, s) is 128 x (JC*RP) 100% contiguous in HBM!
            return wdf_t.t().reshape(HC, nprog, JC, 128, RP).permute(1, 0, 3, 2, 4).reshape(nprog, HC, 128, JC * RP)
        return wdf_t.t().reshape(HC, nprog, JC, 128, RP).permute(1, 3, 0, 2, 4).reshape(nprog, 128, HC * JC * RP)

    def _pack_up(up_t, dt):
        if layout == "v3":
            # [k, r, chunk(s, h)] -> kc=0: 128x4HH, kc=1: 128x4HH, kc=2: 64x4HH, 100% contiguous & zero padding!
            upt = up_t.t().reshape(R, HC, nprog, HH)  # [r, s, k, h]
            blocks = []
            for c0 in range(0, HH, 512):
                cw = min(512, HH - c0)
                blocks.append(upt[..., c0:c0 + cw].permute(2, 0, 1, 3).reshape(nprog, R, HC * cw))
            return torch.cat(blocks, -1).to(dt)
        upt = torch.zeros(KC * 128, D, dtype=dt)
        upt[:R] = up_t.t()
        upt = upt.reshape(KC, 128, HC, nprog, HH)  # [kc, p, s, k, h]
        blocks = []
        for c0 in range(0, HH, 512):
            cw = min(512, HH - c0)
            blocks.append(upt[..., c0:c0 + cw].permute(3, 1, 0, 2, 4).reshape(nprog, 128, KC, HC * cw))
        return torch.cat(blocks, -1).reshape(nprog, 128, KC * HC * HH).to(dt)

    wdf = wdf_f32.to(down.dtype)
    wd = _pack_wd(wdf)
    upk = _pack_up(up, up.dtype)
    out.update(nki_wd=wd.contiguous(), nki_up=upk.contiguous(), nki_w1=w1k.contiguous())
    return out


def to_device(w: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


# --------------------------------------------------------------------------------------------- ops
def grouped_gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS, groups: int = HC) -> torch.Tensor:
    """Per-group Gemma RMSNorm over [..., G*D] with a [G*D] (1+w) affine. Stats fp32, output in x.dtype."""
    xf = x.float()
    g = xf.unflatten(-1, (groups, xf.shape[-1] // groups))
    y = (g * torch.rsqrt(g.square().mean(-1, keepdim=True) + eps)).flatten(-2)
    return (y * (1.0 + weight.float())).to(x.dtype)


def _mix_tail(xn, lora_pre, up_w, hc):
    lora = F.silu(lora_pre.float() / hc).to(xn.dtype)
    gate = F.linear(lora, up_w)
    shp = xn.shape
    mixed = (torch.sigmoid(gate.float()) * xn.float()).unflatten(-1, (hc, shp[-1] // hc)).mean(dim=-2)
    return mixed.to(xn.dtype)


def hc_mix_torch(streams, norm_w, down_w, up_w, inject_w=None, eps: float = EPS, hc: int = HC, down_inject=None):
    """streams [N, HC*H] -> (mixed [N, H], inj [N, HC] | None). Separate down / inject GEMMs."""
    xn = grouped_gemma_rms_norm(streams, norm_w, eps, hc)
    mixed = _mix_tail(xn, F.linear(xn, down_w), up_w, hc)
    inj = F.linear(xn, inject_w) if inject_w is not None else None
    return mixed, inj


def hc_mix_torch_cat(streams, norm_w, down_w, up_w, inject_w=None, eps: float = EPS, hc: int = HC, down_inject=None):
    """As `hc_mix_torch` but one GEMM against `down_inject` [R+HC, HC*H] (falls back to down only without inject)."""
    xn = grouped_gemma_rms_norm(streams, norm_w, eps, hc)
    if down_inject is None:
        return _mix_tail(xn, F.linear(xn, down_w), up_w, hc), None
    r = down_w.shape[0]
    both = F.linear(xn, down_inject)
    return _mix_tail(xn, both[..., :r], up_w, hc), both[..., r:]


def hc_combine_torch(streams, block_output, injection_logits=None, hc: int = HC):
    """streams [N, HC*H] + block_output [N, H] * 2*sigmoid(inj [N, HC] / HC) per stream (unit weight without inj)."""
    res = streams.float().unflatten(-1, (hc, streams.shape[-1] // hc))
    blk = block_output.float().unsqueeze(-2)
    if injection_logits is not None:
        blk = blk * (2.0 * torch.sigmoid(injection_logits.float() / hc)).unsqueeze(-1)
    return (res + blk).flatten(-2).to(streams.dtype)


def make_combine_mix(mix_fn):
    def hc_combine_mix(streams, block_output, injection_logits, norm_w, down_w, up_w, inject_w=None,
                       eps: float = EPS, hc: int = HC, down_inject=None):
        """Fused group between two blocks: combine the previous block, then mix for the next one.
        Returns (new streams [N, HC*H], next block input [N, H], next inj [N, HC] | None). Like the fork, the
        combined state is rounded to the stream dtype (BF16) before the next norm."""
        new = hc_combine_torch(streams, block_output, injection_logits, hc)
        mixed, inj = mix_fn(new, norm_w, down_w, up_w, inject_w, eps, hc, down_inject)
        return new, mixed, inj

    return hc_combine_mix


def call_mix(fn, streams, w: dict, eps: float = EPS, hc: int = HC):
    """Convenience: mix with a `shard_hc_weights` dict (a `prep_nki` dict for the "nki_fused" impl)."""
    if getattr(fn, "takes_weight_dict", False):
        return fn(streams, w, eps, hc)
    return fn(streams, w["norm"], w["down"], w["up"], w.get("inject"), eps, hc, w.get("down_inject"))


# --------------------------------------------------------------------------------------------- NKI (fused impls)
def _make_nki_kernels():
    """{layout: (mix, combine+mix)}: "v2" main's kernels (`hc_main_nki`), "v3" the v3_st kernels (`hc_nki`'s plain
    entries); None on a CPU-only host."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from merlin.serving.qwen3_8_flash_next.neuron.ops import hc_main_nki, hc_nki
    except ImportError:  # CPU-only host without nki / libtorch_neuronx_lite
        return None
    return {lay: (wrap_nki(nki.jit(K.hc_mix_kernel)), wrap_nki(nki.jit(K.hc_combine_mix_kernel)))
            for lay, K in (("v2", hc_main_nki), ("v3", hc_nki))}


_NKI = _make_nki_kernels()  # built at import time: defining nki.jit kernels under dynamo fails


def nki_layout(w: dict) -> str:
    """The `prep_nki` layout of a fused-impl weight dict ("v3": 4-D nki_wd), which selects the kernels."""
    return "v3" if w["nki_wd"].dim() == 4 else "v2"


def check_nki_config(eps: float, hc: int):
    """Guard for the fused hc_mix impls (weight prep and every kernel call): the kernels hard-code eps 1e-6 and 4
    streams."""
    if _NKI is None:
        raise RuntimeError("hc impl nki_fused needs the NKI kernels (nki / libtorch_neuronx_lite not importable)")
    if hc != HC or eps != EPS:
        raise ValueError(f"hc_nki is built for hc={HC}, eps={EPS}; got hc={hc}, eps={eps}")


SELF_TEST_TOL = 8e-3  # rel L2 vs the torch ops (both bf16)


def nki_self_test(device, hidden: int, rows=(2, 32, 128), run=None, log=print, impl: str = "nki_fused") -> dict:
    """Device self-test of the fused hc_mix impl's kernels (`NKI_LAYOUTS`) against the torch ops on fixed random
    inputs (real shapes: hidden H, lora rank 320): the mix (with and without inject) and the combine+mix, at decode and
    prefill row counts. Raises RuntimeError when any output is non-finite or its rel L2 vs torch exceeds SELF_TEST_TOL
    (each is ~2.3e-3 off the fp32 math, as torch is; the removed feature-on-partition decode path was 1.7-3.0e-2 off
    on the SDK 2.33 image, and the former 2e-2 bound let its combine+mix through).
    ``run(fn, *args)``: run one graph and return CPU tensors (default: ``runtime.compile`` on ``device``)."""
    from .head import lnc

    lay = NKI_LAYOUTS[impl]
    if run is None:
        from ..runtime import compile as rt_compile

        def run(fn, *args):
            return [t.cpu() if t is not None else None for t in rt_compile(fn)(*args)]

    g = torch.Generator().manual_seed(4321)
    D = HC * hidden
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))  # noqa: E731
    res, bad = {}, []
    for final in (False, True):
        w = {"norm": torch.randn(D, generator=g) * 0.1, "down": torch.randn(320, D, generator=g) * 0.02,
             "up": torch.randn(D, 320, generator=g) * 0.02,
             "inject": None if final else torch.randn(HC, D, generator=g) * 0.02}
        w = shard_hc_weights({k: (v.bfloat16() if v is not None else None) for k, v in w.items()})
        wd = to_device(prep_nki(w, lnc(), layout=lay), device)
        for n in rows:
            x = (torch.randn(n, D, generator=g) * 0.5).bfloat16().to(device)
            y = (torch.randn(n, hidden, generator=g) * 0.5).bfloat16().to(device)
            ij = torch.randn(n, HC, generator=g).bfloat16().to(device)
            out = {
                "mix": (run(lambda x: hc_mix_nki(x, wd), x), run(lambda x: call_mix(hc_mix_torch, x, wd), x)),
            }
            if not final:
                out["combine_mix"] = (run(lambda s, y, i: hc_combine_mix_nki(s, y, i, wd), x, y, ij),
                                      run(lambda s, y, i: make_combine_mix(hc_mix_torch)(
                                          s, y, i, wd["norm"], wd["down"], wd["up"], wd["inject"]), x, y, ij))
            for op, (a, b) in out.items():
                for j, (ta, tb) in enumerate(zip(a, b)):
                    if ta is None and tb is None:
                        continue
                    key = f"{op}{'_final' if final else ''}[{n}].{j}"
                    e = rel(ta, tb) if ta is not None and tb is not None else float("inf")
                    res[key] = e
                    if not (e < SELF_TEST_TOL and bool(torch.isfinite(ta.float()).all())):
                        bad.append(key)
    log(f"hc_nki({impl}) self-test {'FAILED ' + str(bad) if bad else 'ok'}: max rel vs torch {max(res.values()):.2e} "
        f"over {len(res)} outputs")
    if bad:
        raise RuntimeError(f"hc_nki({impl}) self-test failed on {bad}: {res}")
    return res


def hc_mix_nki(streams, w: dict, eps: float = EPS, hc: int = HC):
    """The fused HC mix kernel of `w`'s layout (`nki_layout`: "v2" `hc_main_nki.hc_mix_kernel`, "v3" `hc_nki`'s
    v3_st one; norm, down/inject GEMM, silu, up GEMM, sigmoid mix in one kernel) on the LNC grid.
    w = `prep_nki(shard_hc_weights(...), layout=...)`. streams [..., 4H] -> (mixed [..., H], inj [..., 4] | None)."""
    check_nki_config(eps, hc)
    P = w["nki_wd"].shape[0]  # the LNC grid prep_nki laid the weights out for
    lead = streams.shape[:-1]
    x = streams.reshape(-1, streams.shape[-1]).contiguous()
    out = _NKI[nki_layout(w)][0][P](x, w["nki_wd"], w["nki_up"], w["nki_w1"])
    mixed, inj = (out, None) if isinstance(out, torch.Tensor) else out
    return mixed.reshape(*lead, -1), (inj.reshape(*lead, -1) if inj is not None else None)


hc_mix_nki.takes_weight_dict = True


def hc_combine_mix_nki(streams, block_output, injection_logits, w: dict, eps: float = EPS, hc: int = HC):
    """The fused HC combine+mix kernel of `w`'s layout (`nki_layout`): combine the previous block into the streams,
    then the next module's mix, in one kernel. Returns (new streams [N, 4H], mixed [N, H], inj [N, 4] | None).
    injection_logits must be given."""
    check_nki_config(eps, hc)
    P = w["nki_wd"].shape[0]
    out = _NKI[nki_layout(w)][1][P](streams.contiguous(), block_output.contiguous(), injection_logits.contiguous(),
                                    w["nki_wd"], w["nki_up"], w["nki_w1"])
    return tuple(out) if len(out) == 3 else (out[0], out[1], None)


IMPLS: dict[str, dict[str, Callable]] = {
    "grouped_norm": {"torch": grouped_gemma_rms_norm},
    "hc_mix": {"torch": hc_mix_torch, "torch_cat": hc_mix_torch_cat,
               # the fused impls (NKI_LAYOUTS): plus every combine fused into its consumer mix (program.py)
               "nki_fused": hc_mix_nki, "nki_fused_v3": hc_mix_nki},
    "hc_combine": {"torch": hc_combine_torch},
    "hc_combine_mix": {"torch": make_combine_mix(hc_mix_torch), "torch_cat": make_combine_mix(hc_mix_torch_cat)},
}
