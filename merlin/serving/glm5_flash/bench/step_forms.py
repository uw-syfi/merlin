"""The decode blocks with one part taken out, for timing (bench/step_probe.py on the device, bench/block_gate.py --form in the
compiler); what the parts cost is in step_probe's docstring. FORMS:

served  the blocks as served.
xh      the mHC seams without comb's 20 Sinkhorn rounds (wrong outputs by design).
bf      the fp32 partials cross the ranks as BF16 (a cast on each side: kernels that write BF16 would gain more).

Never for serving: no profile, config field or served module names a form. A form is in force only inside the launch of a
decode block."""

from __future__ import annotations

import contextlib

FORMS = ("served", "xh", "bf")
BLOCK = "dblk_"  # the decode blocks' region names (Engine._layers_decode_blocks)


def _rs_bf16(x, scope):  # (code of its own: Dynamo's guard on a called global compares the code)
    import torch
    import torch.distributed._functional_collectives as fc

    from merlin.serving.glm5_flash.neuron.engine import engine as E

    y = fc.reduce_scatter_tensor(x.to(torch.bfloat16).contiguous(), "sum", 0, E._GROUPS[scope])
    return y.to(x.dtype)


def swaps() -> dict:
    """form -> [(module, global, what stands there while a block of that form launches)]; builds the kernels, so call it
    after the engine is built (kernels are numbered as they register) and outside any traced region."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.bench import step_forms_nki as N
    from merlin.serving.glm5_flash.neuron.engine import engine as E
    from merlin.serving.glm5_flash.neuron.ops import mhc

    return {"served": [],
            "xh": [(mhc, "_PRE_NORM20_K", wrap_nki(nki.jit(N.hc_pre_norm20_flat_tkg))),
                   (mhc, "_POST_PRE_NORM20_K", wrap_nki(nki.jit(N.hc_post_pre_norm20_flat_tkg)))],
            "bf": [(E, "_rs", _rs_bf16)]}


@contextlib.contextmanager
def in_force(items: list):
    was = [(m, g, getattr(m, g)) for m, g, _ in items]
    if any(w is None for *_, w in was):
        raise RuntimeError(f"nothing to replace: {[(m.__name__, g) for m, g, w in was if w is None]}")
    try:
        for m, g, new in items:
            setattr(m, g, new)
        yield
    finally:
        for m, g, old in was:
            setattr(m, g, old)


class Forms:
    """Launches the engine's decode blocks in the form `self.form`; every other region as served."""

    def __init__(self, eng, table: dict | None = None):
        self.swaps = swaps() if table is None else table
        self.launched = dict.fromkeys(self.swaps, 0)  # decode blocks launched per form
        self.eng, self.orig = eng, eng._compiled
        self.use("served")

    def use(self, form: str) -> None:
        if form not in self.swaps:
            raise ValueError(f"form {form!r}: one of {tuple(self.swaps)}")
        self.form = form
        self.eng._compiled = self.compiled  # (deep_premium_probe.sync_launches takes the engine's hook out)

    def compiled(self, name: str, fn):
        if not name.startswith(BLOCK):
            return self.orig(name, fn)
        self.launched[self.form] += 1
        if self.form == "served":
            return self.orig(name, fn)
        f, items = self.orig(f"{name}_{self.form}", fn), self.swaps[self.form]

        def launch(*a, **kw):
            with in_force(items):
                return f(*a, **kw)

        return launch
