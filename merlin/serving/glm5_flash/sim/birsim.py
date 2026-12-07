"""Reusable CPU BIRSim runner for Trainium2 NKI kernels (no Trainium hardware required).

Wraps the Neuron SDK's `StandaloneKernel(..., target="trn2", _enable_simulation=True)` flow
so contributors running inside `ergo-dev:local` (or any host with `nki` + `neuronx-cc`) can
compile a GLM-5.3-Flash NKI kernel to a real Trainium2 NEFF and simulate its execution in
BIRSim on CPU, catching SBUF allocation, PSUM bank, DGE, and register bugs before touching
silicon.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any


def has_birsim() -> bool:
    """Return True if `nki` and `StandaloneKernel` are importable on this host."""
    try:
        import nki  # noqa: F401
        from nki.framework.compiled import StandaloneKernel  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def birsim_run(
    kernel,
    grid: tuple[int, ...] | int,
    kwargs: dict[str, Any],
    *,
    target: str = "trn2",
    lnc: int = 2,
    artifacts_dir: Path | str | None = None,
):
    """Compile `kernel` to a Trainium2 NEFF via `neuronx-cc` and execute it in CPU BIRSim."""
    import nki
    from nki.framework.compiled import StandaloneKernel

    prev_lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG")
    prev_plat = os.environ.get("NEURON_PLATFORM_TARGET_OVERRIDE")
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target

    tmp_ctx = tempfile.TemporaryDirectory(prefix="merlin_glm5_birsim_") if artifacts_dir is None else None
    art_dir = str(Path(tmp_ctx.name) if tmp_ctx is not None else Path(artifacts_dir))
    try:
        Path(art_dir).mkdir(parents=True, exist_ok=True)
        compiled = nki.jit(kernel)._to_subclass(
            StandaloneKernel,
            target=target,
            _enable_simulation=True,
            artifacts_dir=art_dir,
        )
        grid_arg = grid[0] if (isinstance(grid, tuple) and len(grid) == 1) else grid
        return compiled[grid_arg](**kwargs)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        if prev_lnc is None:
            os.environ.pop("NEURON_LOGICAL_NC_CONFIG", None)
        else:
            os.environ["NEURON_LOGICAL_NC_CONFIG"] = prev_lnc
        if prev_plat is None:
            os.environ.pop("NEURON_PLATFORM_TARGET_OVERRIDE", None)
        else:
            os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = prev_plat
