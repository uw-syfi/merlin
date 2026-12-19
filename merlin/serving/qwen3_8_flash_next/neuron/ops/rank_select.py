"""Plan 165 route c (EngineConfig.row_select "dma"): this rank's block of a replicated tensor without index_select.

Split DP's decode MoE world row gather (engine/program.py `world_gather_rows`) takes this rank's quarter of its TP
group's replicated rows, x [N, H] -> [tp, N / tp, H][tp_rank], before the world all-gather. All ranks run one compiled
program, so the quarter's index is a runtime input (the engine's `tp_rank`, int64 [1]), and `index_select(0,
tp_rank)` lowers to an in-graph bounds check feeding an indirect (DGE) DMA, serially before the all-gather: j772
measured it at 39.9 us per MoE layer at N 64 (B16) and 53.6 at N 96 (B24), against ~5 us for a static slice of the
same bytes.

`rank_block(parts, idx)` copies the block with no SBUF round trip and no arithmetic:
`rank_select_nki.rank_block_kernel`, dynamic-offset HBM -> HBM DMAs of only the rank's own contiguous block (its
offset r x block size from `rank_index`, a static per-rank [1, 1] int32 engine input built once at init, so no
per-step H2D; oob_mode error). The index is data, not program: one NEFF serves every rank. Plan 165 stage 2 (j778)
measured route b (an int16 AND / OR of the blocks with a static per-rank mask; not kept) at 22.7 / 26.0 us over a
static slice per layer at N 64 / 96: the compiler's folded bit-cast load of all R blocks (20 column-tile DMAs of 256 B
rows) and store of the block, ~27 us estimated, against ~1-3 us of engine work. Route c moves the block's bytes once.

`self_test` (Engine start-up with EngineConfig.row_select "dma"): compiled `rank_block` on the index and compiled
`index_select(0, r)` against the host's block r, bit for bit, for every block r, at every row count the engine's
decode gather serves, on planted bit patterns (+-0.0, +-inf, NaN payloads, subnormals, the extreme finite values) and
a permutation of 16-bit patterns; raises on any difference or error (the engine does not start).
"""
from __future__ import annotations

import hashlib
import os
import time
import types
from pathlib import Path

import torch

# 16-bit patterns every self-test block carries (BF16 meaning): +0, -0, +inf, -inf, quiet NaNs (+/-, payloads), NaNs
# with low payload bits (signalling encodings), all-ones, the smallest / largest subnormals (+/-), the smallest normal,
# the largest finite (+/-), one, and 0x8000 / 0xFFFF / 0x7FFF / 0x0001 words.
PLANTED = (0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7FC1, 0x7F81, 0xFF81, 0x7FBF, 0x7FFF, 0xFFFF, 0xFFBF,
           0x0001, 0x8001, 0x007F, 0x807F, 0x0040, 0x0080, 0x8080, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80)


# Route c's static per-rank input: the block index as the kernel reads it ([1, 1] int32 in HBM).
INDEX_DTYPE = torch.int32


def rank_index(n: int, r: int) -> torch.Tensor:
    """[1, 1] int32 on the host: block r of n (route c's static per-rank input, `rank_block`'s idx)."""
    if not 0 <= r < n:
        raise ValueError(f"rank_index: block {r} of {n}")
    return torch.tensor([[r]], dtype=INDEX_DTYPE)


def kernel_source_hash() -> str:
    return hashlib.sha256((Path(__file__).resolve().parent / "rank_select_nki.py").read_bytes()).hexdigest()[:10]


def _make_kernel():
    """wrap_nki(nki.jit(rank_block_kernel)) under a qualname with the kernel file's source hash (B03); None on a host
    without nki / libtorch_neuronx_lite."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import rank_select_nki as K
    except ImportError:
        return None
    fn = K.rank_block_kernel
    fn.__qualname__ = f"rank_block_kernel_{kernel_source_hash()}"
    return wrap_nki(nki.jit(fn))


_KERNEL = _make_kernel()  # built at import time: defining an nki.jit kernel while dynamo traces fails


def lnc() -> int:
    """The LNC grid the kernel launches on (NEURON_LOGICAL_NC_CONFIG, default 2)."""
    return 2 if int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")) >= 2 else 1


def rank_block(parts: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """parts [R, ...] (R contiguous blocks of one shape), idx [1, 1] int32 holding a block r (`rank_index`) ->
    parts[r], bit for bit: on the device `rank_select_nki.rank_block_kernel` (dynamic-offset HBM -> HBM DMAs of the
    block only, oob_mode error); on a host tensor `rank_block_host` (the kernel in the NKI simulator where nki is
    importable, else torch's index_select)."""
    if parts.device.type == "cpu":
        return rank_block_host(parts, idx)
    if _KERNEL is None:
        raise RuntimeError("rank_select.rank_block: no nki / libtorch_neuronx_lite on this host")
    if idx.dtype != INDEX_DTYPE or tuple(idx.shape) != (1, 1):
        raise TypeError(f"rank_block: idx [1, 1] int32, got {tuple(idx.shape)} {idx.dtype}")
    out = _KERNEL[lnc()](parts.reshape(parts.shape[0], -1), idx)
    return out.reshape(parts.shape[1:])


# numpy dtypes of the kernel's simulated operands (bf16 through ml_dtypes)
_SIM_DTYPES = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.int16: "int16", torch.float32: "float32",
               torch.int32: "int32"}


def _sim_kernel():
    try:
        import ml_dtypes  # noqa: F401
        import nki
        import numpy  # noqa: F401

        from . import rank_select_nki as K
    except ImportError:
        return None
    return nki.simulate(nki.jit(K.rank_block_kernel))


def rank_block_host(parts: torch.Tensor, idx: torch.Tensor, nprog: int | None = None, sim: bool | None = None):
    """`rank_block` on host tensors: the kernel in the NKI simulator on the LNC grid (nprog: `lnc()`) when nki is
    importable (sim None) or sim, else torch's parts.index_select(0, r)[0] (sim None on a host without nki)."""
    if idx.dtype != INDEX_DTYPE or tuple(idx.shape) != (1, 1):
        raise TypeError(f"rank_block: idx [1, 1] int32, got {tuple(idx.shape)} {idx.dtype}")
    k = _sim_kernel() if sim is not False else None
    if k is None:
        if sim:
            raise RuntimeError("rank_select.rank_block_host: sim needs nki, numpy and ml_dtypes")
        return parts.index_select(0, idx.reshape(1).long())[0]
    import ml_dtypes
    import numpy as np

    if parts.dtype not in _SIM_DTYPES:
        raise TypeError(f"rank_block_host: dtype {parts.dtype}")
    nd = ml_dtypes.bfloat16 if parts.dtype == torch.bfloat16 else np.dtype(_SIM_DTYPES[parts.dtype])
    flat = parts.detach().contiguous().reshape(parts.shape[0], -1)
    # copies: the simulator writes its inputs back through a float cast (NaN payloads canonicalized), never the caller's
    a = flat.view(torch.uint8).numpy().copy().view(nd).reshape(flat.shape)
    out = k[nprog or lnc()](a, idx.detach().contiguous().numpy().copy())
    o = np.ascontiguousarray(np.asarray(out)).view(np.uint8)
    return torch.from_numpy(o.copy()).view(parts.dtype).reshape(parts.shape[1:])


def planted_bits(n_rows: int, width: int, n_blocks: int, seed: int = 165) -> torch.Tensor:
    """int16 [n_rows, width] test words, n_rows % n_blocks == 0: every block starts with `PLANTED` and its block index
    in its first and last rows (the edges of the block), the rest a per-block permutation of the 16-bit patterns
    (distinct blocks: picking the wrong block always differs)."""
    if n_rows % n_blocks:
        raise ValueError(f"planted_bits: {n_rows} rows over {n_blocks} blocks")
    per = n_rows // n_blocks * width
    if per < 1:
        raise ValueError(f"planted_bits: empty blocks ({n_rows} rows x {width} over {n_blocks})")
    g = torch.Generator().manual_seed(seed)
    p = torch.tensor(PLANTED, dtype=torch.int64)
    n_p = min(len(p), (per - 1) // 2)  # planted words at each end of a block (all of them at the served shapes)
    blocks = []
    for k in range(n_blocks):
        off = int(torch.randint(0, 1 << 16, (1,), generator=g))
        w = (torch.arange(per, dtype=torch.int64) * 40503 + off + 7919 * k) % (1 << 16)  # odd multiplier: a bijection
        if n_p:
            w[:n_p] = p[:n_p]
            w[per - n_p:] = p[:n_p].flip(0)
        w[n_p] = k  # the block's own index word (a subnormal as BF16): blocks always differ
        blocks.append(w)
    words = torch.cat(blocks).reshape(n_rows, width)
    return torch.where(words >= 1 << 15, words - (1 << 16), words).to(torch.int16)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().view(torch.int16)


def _own_code(fn, name: str):
    """fn under a code object of its own (program.compile_region's form): dynamo keeps a code object's compiled graphs,
    and with them their loaded programs, as long as the code object lives; a nested function's code object lives as
    long as its module, so without this the self-test's programs would stay loaded in every engine."""
    code = fn.__code__.replace(co_name=name, co_qualname=name)
    return types.FunctionType(code, fn.__globals__, name, fn.__defaults__, fn.__closure__)


def self_test(device, rows, width: int, n_blocks: int, compile_fn=None, data_dtype: torch.dtype = torch.bfloat16,
              log=print) -> dict:
    """Plan 165's start-up check of the row select "dma" (no collective; every rank alike): for every N in `rows` (N %
    n_blocks == 0) x [N, width] `data_dtype` of `planted_bits`, and every block r: compiled
    rank_block(x.reshape(n_blocks, N / n_blocks, width), rank_index(r)) (the NKI kernel in a NEFF of its own per N)
    and compiled x.reshape(...).index_select(0, [r])[0] (today's form) both equal the host's block r bit for bit.
    compile_fn: rt.compile on the device (None: eager, the CPU tests; on the host the kernel runs in the NKI simulator
    where nki is importable). Raises RuntimeError on any difference (both sides' first differing words printed) or
    error. Returns a report."""
    if data_dtype.itemsize != 2:
        raise ValueError(f"rank_select.self_test: 16-bit data, got {data_dtype}")
    t0 = time.time()
    rep = dict(ok=False, mode="dma", rows=sorted(int(n) for n in rows), width=int(width), n_blocks=int(n_blocks),
               index_dtype=str(INDEX_DTYPE).replace("torch.", ""),
               data_dtype=str(data_dtype).replace("torch.", ""), planted=len(PLANTED), checks=0)
    cf = compile_fn or (lambda f: f)
    side_name = "rank_block"

    def block(x, i, n_blocks=n_blocks):
        return rank_block(x.reshape(n_blocks, x.shape[0] // n_blocks, *x.shape[1:]), i)

    def index(x, r, n_blocks=n_blocks):
        return x.reshape(n_blocks, x.shape[0] // n_blocks, *x.shape[1:]).index_select(0, r)[0]

    for N in rep["rows"]:
        if N % n_blocks:
            raise ValueError(f"rank_select.self_test: N {N} is not a multiple of {n_blocks} blocks")
    bad, N = [], None
    try:
        for N in rep["rows"]:
            host = planted_bits(N, width, n_blocks).view(data_dtype)
            ref = host.reshape(n_blocks, N // n_blocks, width)
            x = host.to(device)
            # fresh compiled functions per N (one program each, every r), each on its own code object: released with
            # them when the self-test returns (no device memory left behind)
            f_side = cf(_own_code(block, f"rank_select_block_n{N}"))
            f_index = cf(_own_code(index, f"rank_select_index_n{N}"))
            for r in range(n_blocks):
                m = rank_index(n_blocks, r).to(device)
                idx = torch.tensor([r], dtype=torch.int64).to(device)
                want = _bits(ref[r])
                for side, got in ((side_name, f_side(x, m)), ("index_select", f_index(x, idx))):
                    g = _bits(got)
                    rep["checks"] += 1
                    if g.shape != want.shape or not torch.equal(g, want):
                        diff = (g != want).nonzero()[:4].tolist() if g.shape == want.shape else []
                        msg = (f"N {N} block {r} {side}: shape {tuple(g.shape)} vs {tuple(want.shape)}, "
                               f"{int((g != want).sum()) if g.shape == want.shape else 'n/a'} words differ; first "
                               + ", ".join(f"[{i}, {j}] got 0x{int(g[i, j]) & 0xFFFF:04x} "
                                           f"want 0x{int(want[i, j]) & 0xFFFF:04x}" for i, j in diff))
                        log(f"rank_select self-test MISMATCH {msg}")
                        bad.append(msg)
            del f_side, f_index, x
    except Exception as e:  # a compile or run error fails the check too, under its name (the engine does not start)
        log(f"rank_select self-test ERROR at N {N}: {type(e).__name__}: {e}")
        raise RuntimeError(f"rank_select self-test error at N {N} after {rep['checks']} checks: "
                           f"{type(e).__name__}: {str(e)[:800]}") from e
    rep.update(ok=not bad, s=round(time.time() - t0, 2), mismatches=bad[:8])
    if bad:
        raise RuntimeError(f"rank_select self-test failed ({len(bad)} of {rep['checks']} checks): {bad[:3]}")
    log(f"rank_select self-test passed: {side_name} == index_select == host, bit for bit, N {rep['rows']} x width "
        f"{width}, {n_blocks} blocks, index {rep['index_dtype']}, "
        f"{rep['checks']} checks, {rep['s']} s")
    return rep
