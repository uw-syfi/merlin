"""The decode seams `mhc_nki.hc_pre_norm20_tkg` / `hc_post_pre_norm20_tkg` without comb's Sinkhorn, for timing only
(bench/step_forms.py, form xh; wrong outputs by design). Entry functions of their own, because the NKI compile cache keys a
program by its entry's text; the served module is unchanged.

One instruction writes the uniform mix 1/4 where the 20 rounds stood: raw logits would grow over 45 layers until a row is
not finite, and such a row does not pick its replayed experts."""

import types

import nki.isa as nisa
import nki.language as nl

from merlin.serving.glm5_flash.neuron.ops import mhc_nki as M


def _rebind(fn, **names):
    """`fn` with the module globals `names` replaced in its calls."""
    missing = [n for n in names if n not in fn.__globals__ or n not in fn.__code__.co_names]
    if missing:
        raise RuntimeError(f"{fn.__name__} does not use {missing}: the ablation would leave the part in")
    return types.FunctionType(fn.__code__, {**fn.__globals__, **names}, fn.__name__, fn.__defaults__, fn.__closure__)


def _flat_comb(z, N):
    """In `mhc_nki._sinkhorn20`'s place: comb = 1/4 everywhere, from z's block so that the store still waits for it."""
    c = nl.ndarray((M.PMAX, N, M.HC, M.HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=c, data=z[:, :, 2:M.NC // M.HC, :], op0=nl.multiply, operand0=0.0, op1=nl.add,
                       operand1=1.0 / M.HC, engine=nisa.engine.vector)
    return c


def hc_pre_norm20_flat_tkg(streams, fnT, cst, nw):
    """Timing only: `mhc_nki.hc_pre_norm20_tkg` without comb's Sinkhorn."""
    return _rebind(M.hc_pre_norm20_tkg, _sinkhorn20=_flat_comb)(streams, fnT, cst, nw)


def hc_post_pre_norm20_flat_tkg(y, streams, coef_in, fnT, cst, nw):
    """Timing only: `mhc_nki.hc_post_pre_norm20_tkg` without comb's Sinkhorn."""
    return _rebind(M.hc_post_pre_norm20_tkg, _sinkhorn20=_flat_comb)(y, streams, coef_in, fnT, cst, nw)
