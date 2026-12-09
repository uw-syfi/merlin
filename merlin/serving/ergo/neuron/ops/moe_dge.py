"""dge_mode choice for the static DMAs (no scalar / vector offset) of the MoE NKI kernels (issue #79).

ERGO_MOE_STATIC_DGE (read at import; kernels read `STATIC_DGE` at trace time, so tests can set it directly):
    ""      (default) the kernels' original choice: explicit HWDGE where they pin a trigger queue, else the compiler
            default;
    "none"  every static DMA uses compile-time descriptors (dge_mode=none). dge_mode=none takes no trigger queue
            (`engine=` is HWDGE-only), so DMAs spread over the SP / ACT queues lose that placement;
    "small" dge_mode=none only on the static DMAs that do not pin a queue (small tables, x rows, outputs); the
            queue-pinned weight streams keep HWDGE.
Outputs are bitwise identical in every mode (descriptor generation only).

Measured on one Trn2 LNC2 core (neuron-bench, real inputs, 2 interleaved rounds, outputs compared bitwise; issue #79):
    moe_ep_decode (allrows, lr kwargs, E_L 4):  T=1  195 -> 181 us (none / small),  T=8  582 -> 572,  T=32  621 -> 618
    ergo_router (decode, T 8 / 32):             37 -> 34 (none) / 35 (small),  38 -> 35 / 37
    ergo_router x8 back-to-back (gate stream):  147 -> 161 (none: the 4 MiB gate stream loses its SP / ACT HWDGE
                                                split) / 152 (small)
    ergo_router_rows (T 4096):                  211 -> 211 / 212
The prefill kernel (`moe_ep_prefill`) is not covered: dge_mode=none on its static DMAs measured +0.2% (T 1024 / 4096).
"""

import os

import nki.isa as nisa

STATIC_DGE = os.environ.get("ERGO_MOE_STATIC_DGE", "")


def sdge(default=None, engine=None) -> dict:
    """dma_copy kwargs for one static DMA whose original mode is `default` (None: compiler default) on `engine`."""
    if STATIC_DGE == "none" or (STATIC_DGE == "small" and default is None):
        return dict(dge_mode=nisa.dge_mode.none)
    if default is None:
        return {}
    return dict(dge_mode=default, engine=engine) if engine is not None else dict(dge_mode=default)
