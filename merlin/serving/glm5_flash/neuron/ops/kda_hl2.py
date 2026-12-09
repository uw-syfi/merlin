"""The fused KDA decode kernels (`kda_decode_fused_nki`) at Hl 2 heads per rank, one head per LNC2 program: the KDA
decode of the latency layout (decode_layout "l64", TP32; the C1 / C2 / C4 profiles, wired by the l64 engine).

At Hp 1 a program has NT = 2 + 3 Hp = 5 in-projection tiles, fewer than the production ring's RING = 6 slots, which
the production kernel asserts against. This module builds a variant of the production module by source replacement
(`REPL`, applied to the text before the retained round-17 kernel, which stays as it is):
  - RING = 5: every tile has its own slot; x is staged in the last one, which its tile refills after the transposes;
  - the o_proj^T heads load right behind that last tile (the production body loads them behind the last ring refill,
    which never happens when NT == RING);
  - x^T's PSUM columns are padded to even (B odd, the 1-row bucket: bf16 PSUM transposes must start 4-byte aligned).
Every compute instruction is the production kernel's. The variant's source is a content-addressed file (nki.jit reads
the kernel's source) registered as `kda_decode_fused_nki_hl2` of this package, so the NKI compile-cache salt
(`nki_cache_key.source_salt`) covers its full text. An anchor that does not occur exactly once raises at import.

Callers (wrap_nki on the LNC2 grid, built once, outside any traced region):
  ip_kernel()     stage A in place (`kda_decode_fused_tkg_ip_a`), arguments `kda.decode_fused_args`: the l64 decode
                  (stage B and its pair / quad chains do not run at Hp 1: their selector matmuls contract over 128
                  partitions against 32 Hp).
  chain_kernel()  stage A in chain mode (`kda_decode_fused_tkg_ip_a_chain`), arguments `chain_args`: the C1 MTP
                  verify (the k + 1 rows of one request, per-row state snapshots).

Ported from glm5-trn2 00974375 (glmflash/neuron/ops/kda_hl2.py; the chain mode from afef5453).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

_BASE = Path(__file__).with_name("kda_decode_fused_nki.py")
_CUT = "def kda_decode_fused_tkg_r17("  # round 17's retained kernel (kept last) stays as it is
_NAME = __name__.rpartition(".")[0] + ".kda_decode_fused_nki_hl2"

REPL = {
    "RING = 6  #": "RING = 5  #",
    "    load_tile(RING - 1)  # into the staging slot, after the transposes read it\n":
        "    load_tile(RING - 1)  # into the staging slot, after the transposes read it\n"
        "    if OPROJ_EARLY and NT == RING:  # Hl 2: no ring refill follows; o_proj^T right behind the last tile\n"
        "        for i in range(Hp):\n"
        "            load_oproj(i)\n",
    "    pxT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.psum)\n    for kt in range(KT):\n"
    "        nisa.nc_transpose(dst=pxT[:, kt, :], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)\n"
    "    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]\n"
    "    nisa.tensor_copy(dst=xT, src=pxT, engine=vec)\n":
        "    pxT = nl.ndarray((PMAX, KT, B + B % 2), dtype=bf16, buffer=nl.psum)\n    for kt in range(KT):\n"
        "        nisa.nc_transpose(dst=pxT[:, kt, 0:B], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)\n"
        "    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]\n"
        "    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:B], engine=vec)\n",
}


def patched_source(src: str | None = None) -> str:
    """The variant's source: `REPL` applied to the production module's text (`src`, default the file) before `_CUT`.
    Raises RuntimeError naming the anchor when one does not occur exactly once."""
    src = _BASE.read_text() if src is None else src
    if src.count(_CUT) != 1:
        raise RuntimeError(f"kda_hl2: {_CUT!r} must occur once in {_BASE.name} (found {src.count(_CUT)})")
    cut = src.index(_CUT)
    body, tail = src[:cut], src[cut:]
    for i, (a, b) in enumerate(REPL.items()):
        n = body.count(a)
        if n != 1:
            raise RuntimeError(f"kda_hl2: anchor {i} of REPL occurs {n} times (expected once) in {_BASE.name} before "
                               f"{_CUT!r}; the production KDA decode kernel changed, re-derive the Hl-2 patch:\n{a}")
        body = body.replace(a, b)
    return body + tail


SOURCE = patched_source()  # checked at import: a stale anchor fails here, not at the first kernel build
_MOD = None
_IP = None
_CHAIN = None


def module():
    """The variant module (built once): `SOURCE` in a content-addressed file, registered in sys.modules as `_NAME`."""
    global _MOD
    if _MOD is None:
        d = Path(tempfile.gettempdir()) / f"glm5_flash_kda_hl2_{hashlib.sha256(SOURCE.encode()).hexdigest()[:16]}"
        path = d / "kda_decode_fused_nki_hl2.py"
        if not path.exists() or path.read_text() != SOURCE:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".{os.getpid()}.tmp"
            tmp.write_text(SOURCE)
            os.replace(tmp, path)
        spec = importlib.util.spec_from_file_location(_NAME, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_NAME] = mod
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def _wrap(name: str):
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    return wrap_nki(nki.jit(getattr(module(), name)))


def ip_kernel():
    """The Hl-2 stage-A in-place kernel as a wrap_nki caller (grid [2]), built once."""
    global _IP
    if _IP is None:
        _IP = _wrap("kda_decode_fused_tkg_ip_a")
    return _IP


def chain_kernel():
    """The Hl-2 stage-A kernel in chain mode (`kda_decode_fused_tkg_ip_a_chain`: the B rows are consecutive positions
    of one request, row b's post-row state snapshotted into slots_out[b]) as a wrap_nki caller, built once."""
    global _CHAIN
    if _CHAIN is None:
        _CHAIN = _wrap("kda_decode_fused_tkg_ip_a_chain")
    return _CHAIN


def chain_args(x, w, conv_pool, ssm_pool, slot_in, slots_out):
    """The chain kernel's inputs: `kda.decode_fused_args` with every row reading slot_in [1] int32, plus the per-row
    write slots slots_out [B] int32 (distinct, not slot_in), both clamped to [0, S - 1]."""
    from . import kda

    B = x.shape[0]
    a = kda.decode_fused_args(x, w, conv_pool, ssm_pool, slot_in.view(1).expand(B))
    return a[:6] + (kda.decode_slots(slots_out, conv_pool.shape[0], B),) + a[6:]
