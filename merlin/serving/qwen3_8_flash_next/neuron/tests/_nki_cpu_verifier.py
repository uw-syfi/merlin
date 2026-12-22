"""Faithful CPU NKI-ISA execution & SDK 2.33 invariant verifier for testing `*_nki.py` kernels when `nki` is absent.

Runs the ACTUAL Python kernel source across LNC2 programs (`pid = 0, 1`) in synchronized threads with exact Neuron
ISA semantics (Layout-A snake `nisa.topk`, batched SWDGE column-major `vector_offset`, `scalar_offset` tensor-stride
indexing, fp32 PSUM accumulation + ScalarE fp32 `exp` reduction before bf16 rounding, unsigned `uint16`/`uint32` views)
and enforces SDK 2.33 invariants at runtime:
  - B01: `nc_n_gather` source width <= 2048 cols.
  - B02: `nc_n_gather` full PMAX = 128 partitions.
  - B07: zero `oob_mode.skip` + exact runtime DMA bounds check on every access.
  - B08: identical `nl.fori_loop` trip count sequences across LNC2 programs 0 and 1.
  - B14: PSUM bank <= 2 KiB/partition, zero PSUM allocated/live across `nl.fori_loop`, even bf16 PSUM transpose
         row stride (`NCC_INLA001`), bit ops write `nl.int32`, SBUF `.ap` free dims <= 2, `tensor_scalar` SBUF
         `operand0` must be `fp32` `(P, 1)`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import sys
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path

import torch


# --------------------------------------------------------------------------------------------- Dtypes & Buffers
class _Dtype:
    def __init__(self, name: str, torch_dtype: torch.dtype, nbytes: int, unsigned: bool = False):
        self.name = name
        self.torch_dtype = torch_dtype
        self.nbytes = nbytes
        self.unsigned = unsigned

    def __repr__(self):
        return f"nl.{self.name}"


F32 = _Dtype("float32", torch.float32, 4, False)
BF16 = _Dtype("bfloat16", torch.bfloat16, 2, False)
FP8 = _Dtype("float8_e4m3", torch.float8_e4m3fn, 1, False)
I32 = _Dtype("int32", torch.int32, 4, False)
U32 = _Dtype("uint32", torch.int32, 4, True)
U16 = _Dtype("uint16", torch.int16, 2, True)
U8 = _Dtype("uint8", torch.uint8, 1, True)

_TORCH_TO_DTYPE = {
    torch.float32: F32,
    torch.bfloat16: BF16,
    torch.float8_e4m3fn: FP8,
    torch.int32: I32,
    torch.uint8: U8,
}


class _Buffer:
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return f"nl.{self.name}"


SBUF = _Buffer("sbuf")
PSUM = _Buffer("psum")
SHARED_HBM = _Buffer("shared_hbm")
PRIVATE_HBM = _Buffer("private_hbm")


# --------------------------------------------------------------------------------------------- Runtime State (TLS)
@dataclass
class _SharedRun:
    nprog: int
    barrier: threading.Barrier
    shared_allocs: list = field(default_factory=list)
    shared_lock: threading.Lock = field(default_factory=threading.Lock)
    send_slots: dict = field(default_factory=dict)
    loop_trips: list = field(default_factory=lambda: [[], []])
    stats: dict = field(default_factory=lambda: {
        "fori_loops": 0,
        "fori_total_trips": 0,
        "nc_n_gather_calls": 0,
        "nc_matmul_calls": 0,
        "nc_transpose_calls": 0,
        "dma_copy_calls": 0,
        "topk_calls": 0,
        "max_psum_bytes_per_part": 0,
    })
    stats_lock: threading.Lock = field(default_factory=threading.Lock)


_TLS = threading.local()

# `nisa.topk(sorted=False)` returns the top-K set in an unspecified order. Tests that must not depend on that order
# set shuffle=True (`topk_unsorted_shuffle()`): every unsorted topk then returns its K results permuted per row.
TOPK_UNSORTED = {"shuffle": False, "seed": 0, "calls": 0}


def _ctx():
    return _TLS.ctx


def _bump(key: str, delta: int = 1):
    sh = _ctx()["shared"]
    with sh.stats_lock:
        sh.stats[key] = sh.stats.get(key, 0) + delta


def _max_stat(key: str, val: int):
    sh = _ctx()["shared"]
    with sh.stats_lock:
        if val > sh.stats.get(key, 0):
            sh.stats[key] = val


# --------------------------------------------------------------------------------------------- SimTensor & AccessPattern
class AccessPattern:
    def __init__(self, tensor: "SimTensor", pattern: list, offset: int = 0,
                 scalar_offset: "SimTensor | None" = None, vector_offset: "SimTensor | None" = None,
                 indirect_dim: int = 0):
        self.tensor = tensor
        self.pattern = [[int(s), int(n)] for s, n in pattern]
        self.offset = int(offset)
        self.scalar_offset = scalar_offset
        self.vector_offset = vector_offset
        self.indirect_dim = int(indirect_dim)
        # B14: SBUF .ap free dims <= 2 (total pattern dims <= 3: 1 partition + <= 2 free dims)
        if tensor.buffer is SBUF and len(self.pattern) > 3:
            raise AssertionError(f"B14 violation: SBUF .ap has {len(self.pattern) - 1} free dims (> 2): {self.pattern}")

    @property
    def dtype(self) -> _Dtype:
        return self.tensor.dtype

    @property
    def buffer(self) -> _Buffer:
        return self.tensor.buffer

    def _flat_indices(self) -> tuple[torch.Tensor, tuple[int, ...]]:
        t = self.tensor
        flat_n = t._raw.numel()
        off = self.offset
        if self.scalar_offset is not None:
            so = int(self.scalar_offset.read_scalar())
            t_stride = math.prod(t.shape[self.indirect_dim + 1:])
            off += so * t_stride
        if self.vector_offset is None:
            shape = tuple(n for _, n in self.pattern)
            idx = torch.zeros(shape, dtype=torch.int64) + off
            for d, (s, n) in enumerate(self.pattern):
                v = torch.arange(n, dtype=torch.int64) * s
                view_shape = [1] * len(shape)
                view_shape[d] = n
                idx = idx + v.view(*view_shape)
            if idx.numel() > 0:
                mn, mx = int(idx.min().item()), int(idx.max().item())
                if mn < 0 or mx >= flat_n:
                    raise AssertionError(
                        f"B07 OOB access on {t.buffer} shape={t.shape}: flat idx [{mn}, {mx}] outside [0, {flat_n})"
                    )
            return idx.reshape(-1), shape

        # Vector offset (SWDGE gather): indirect_dim must be 0
        if self.indirect_dim != 0:
            raise AssertionError(f"vector_offset with indirect_dim={self.indirect_dim} != 0")
        t_stride0 = math.prod(t.shape[1:])
        vo = self.vector_offset.read_i64()
        assert vo.dim() == 2, f"vector_offset must be 2D, got {vo.shape}"
        # Neuron ISA batched SWDGE reads vector_offset COLUMN-MAJOR!
        rows = vo.T.contiguous().reshape(-1)
        assert self.pattern[0][1] == rows.numel(), (
            f"vector_offset count {rows.numel()} != pattern[0][1] {self.pattern[0][1]}"
        )
        assert self.pattern[0][0] == t_stride0, (
            f"pattern[0][0] {self.pattern[0][0]} != row stride {t_stride0}"
        )
        if rows.numel() > 0:
            mn_r, mx_r = int(rows.min().item()), int(rows.max().item())
            if mn_r < 0 or mx_r >= t.shape[0]:
                raise AssertionError(
                    f"B07 OOB SWDGE row idx [{mn_r}, {mx_r}] outside [0, {t.shape[0]})"
                )
        inner_pat = self.pattern[1:]
        inner_shape = tuple(n for _, n in inner_pat)
        inner = torch.zeros(inner_shape, dtype=torch.int64) + off
        for d, (s, n) in enumerate(inner_pat):
            v = torch.arange(n, dtype=torch.int64) * s
            vs = [1] * len(inner_shape)
            vs[d] = n
            inner = inner + v.view(*vs)
        if inner.numel() > 0:
            mn_i, mx_i = int(inner.min().item()), int(inner.max().item())
            if mn_i < 0 or mx_i >= t_stride0:
                raise AssertionError(
                    f"B07 OOB SWDGE inner idx [{mn_i}, {mx_i}] outside [0, {t_stride0})"
                )
        flat_idx = (rows[:, None] * t_stride0 + inner.reshape(1, -1)).reshape(-1)
        out_shape = (rows.numel(),) + inner_shape
        return flat_idx, out_shape

    def read_raw(self) -> torch.Tensor:
        idx, shape = self._flat_indices()
        flat = self.tensor._raw.reshape(-1)
        return flat.index_select(0, idx).reshape(shape)

    def write_raw(self, vals: torch.Tensor):
        idx, shape = self._flat_indices()
        v = vals.reshape(-1)
        assert v.numel() == idx.numel(), f"AP write numel mismatch: {v.numel()} vs {idx.numel()} ({shape})"
        flat = self.tensor._raw.reshape(-1)
        src = v.to(flat.dtype)

        def _do():
            if flat.dtype == torch.float8_e4m3fn:
                flat.view(torch.uint8).index_copy_(0, idx, src.contiguous().view(torch.uint8))
            else:
                flat.index_copy_(0, idx, src)

        if self.tensor.buffer is SHARED_HBM:
            with _ctx()["shared"].shared_lock:
                _do()
        else:
            _do()


class SimTensor:
    def __init__(self, raw: torch.Tensor, dtype: _Dtype, buffer: _Buffer, loop_depth: int = 0):
        self._raw = raw
        self.dtype = dtype
        self.buffer = buffer
        self._loop_depth = loop_depth

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._raw.shape)

    def _check_psum_loop(self):
        if self.buffer is PSUM:
            cur = _ctx()["loop_depth"]
            if cur > self._loop_depth:
                raise AssertionError(
                    f"B14 NCC_IBIR092 violation: PSUM tensor allocated at loop depth {self._loop_depth} "
                    f"accessed inside nl.fori_loop at depth {cur}"
                )

    def __getitem__(self, key) -> "SimTensor":
        self._check_psum_loop()
        return SimTensor(self._raw[key], self.dtype, self.buffer, self._loop_depth)

    def reshape(self, shape) -> "SimTensor":
        self._check_psum_loop()
        return SimTensor(self._raw.reshape(shape), self.dtype, self.buffer, self._loop_depth)

    def view(self, dtype: _Dtype) -> "SimTensor":
        """Bit reinterpretation. A view to another element size rescales the last dim by the byte ratio (as
        `NkiTensor.view`: little-endian, e.g. fp32 [P, N] -> uint16 [P, 2 N], element 2 c = low half of c), which
        needs a unit-stride last dim."""
        self._check_psum_loop()
        if dtype.nbytes != self.dtype.nbytes:
            assert self._raw.dim() >= 1 and self._raw.stride(-1) == 1, (
                f"view {self.dtype} -> {dtype} needs a unit-stride last dim, got stride={self._raw.stride()}")
            assert (self.shape[-1] * self.dtype.nbytes) % dtype.nbytes == 0, (
                f"view byte mismatch: {self.dtype} {self.shape} -> {dtype}")
        return SimTensor(self._raw.view(dtype.torch_dtype), dtype, self.buffer, self._loop_depth)

    def expand_dim(self, dim: int) -> "SimTensor":
        self._check_psum_loop()
        return SimTensor(self._raw.unsqueeze(dim), self.dtype, self.buffer, self._loop_depth)

    def broadcast(self, dim: int, size: int) -> "SimTensor":
        self._check_psum_loop()
        sh = list(self.shape)
        assert sh[dim] == 1, f"broadcast on non-unit dim {dim} of shape {sh}"
        sh[dim] = size
        return SimTensor(self._raw.expand(*sh), self.dtype, self.buffer, self._loop_depth)

    def permute(self, dims) -> "SimTensor":
        self._check_psum_loop()
        return SimTensor(self._raw.permute(dims), self.dtype, self.buffer, self._loop_depth)

    def ap(self, pattern, offset=0, scalar_offset=None, vector_offset=None, indirect_dim=0) -> AccessPattern:
        self._check_psum_loop()
        return AccessPattern(self, pattern, offset=offset, scalar_offset=scalar_offset,
                             vector_offset=vector_offset, indirect_dim=indirect_dim)

    def read_raw(self) -> torch.Tensor:
        self._check_psum_loop()
        return self._raw.clone()

    def write_raw(self, vals: torch.Tensor):
        self._check_psum_loop()
        src_v = vals.reshape(self.shape).to(self._raw.dtype)
        if self.buffer is SHARED_HBM:
            with _ctx()["shared"].shared_lock:
                self._raw.copy_(src_v)
        else:
            self._raw.copy_(src_v)

    def read_i64(self) -> torch.Tensor:
        raw = self.read_raw()
        if self.dtype is U32:
            return raw.to(torch.int64) & 0xFFFFFFFF
        if self.dtype is U16:
            return raw.to(torch.int64) & 0xFFFF
        if self.dtype is U8:
            return raw.to(torch.int64)
        return raw.to(torch.int64)

    def read_scalar(self) -> int:
        assert self._raw.numel() == 1
        return int(self.read_i64().item())


def _read_val(x) -> tuple[torch.Tensor, _Dtype]:
    if isinstance(x, AccessPattern):
        return x.read_raw(), x.dtype
    if isinstance(x, SimTensor):
        return x.read_raw(), x.dtype
    raise TypeError(f"unexpected operand type: {type(x)}")


def _write_val(dst, vals: torch.Tensor, src_dtype: _Dtype | None = None):
    d_dt = dst.dtype
    if src_dtype is U16 and d_dt is I32:
        out = (vals.to(torch.int64) & 0xFFFF).to(torch.int32)
    elif src_dtype is U32 and d_dt is I32:
        out = vals.to(torch.int32)
    elif d_dt is U16:
        out = (vals.to(torch.int64) & 0xFFFF).to(torch.int16)
    elif d_dt is U32:
        out = (vals.to(torch.int64) & 0xFFFFFFFF).to(torch.int32)
    elif d_dt is I32:
        if vals.is_floating_point():
            out = torch.round(vals).to(torch.int32)
        else:
            out = vals.to(torch.int32)
    elif d_dt is F32:
        if src_dtype is U16:
            out = (vals.to(torch.int64) & 0xFFFF).to(torch.float32)
        elif src_dtype is U32:
            out = (vals.to(torch.int64) & 0xFFFFFFFF).to(torch.float32)
        else:
            out = vals.to(torch.float32)
    elif d_dt is BF16:
        out = vals.to(torch.bfloat16)
    elif d_dt is FP8:
        out = vals if vals.dtype == torch.float8_e4m3fn else vals.to(torch.float32).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
    elif d_dt is U8:
        out = vals.to(torch.uint8)
    else:
        raise ValueError(f"unsupported dst dtype {d_dt}")
    dst.write_raw(out)


# --------------------------------------------------------------------------------------------- Operators
_BIT_OPS = {"bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"}
_CMP_OPS = {"equal", "not_equal", "greater", "greater_equal", "less", "less_equal"}


def _apply_op(op_name: str, a, b):
    a_is_t = isinstance(a, torch.Tensor)
    b_is_t = isinstance(b, torch.Tensor)
    if op_name in _BIT_OPS:
        ai = a.to(torch.int64) if a_is_t else int(a)
        bi = b.to(torch.int64) if b_is_t else int(b)
        if op_name == "bitwise_and":
            res = ai & bi
        elif op_name == "bitwise_or":
            res = ai | bi
        elif op_name == "bitwise_xor":
            res = ai ^ bi
        elif op_name == "left_shift":
            res = (ai << bi)
        elif op_name == "right_shift":
            ai32 = ai.to(torch.int32) if a_is_t else int(ai)
            bi32 = bi.to(torch.int32) if b_is_t else int(bi)
            res = (ai32 >> bi32).to(torch.int64) if isinstance(ai32, torch.Tensor) else int(ai32) >> int(bi32)
        else:
            raise ValueError(op_name)
        return res.to(torch.int32)

    use_f = ((a_is_t and a.is_floating_point()) or (not a_is_t and isinstance(a, float))
             or (b_is_t and b.is_floating_point()) or (not b_is_t and isinstance(b, float)))
    if use_f:
        af = a.to(torch.float32) if a_is_t else float(a)
        bf = b.to(torch.float32) if b_is_t else float(b)
    else:
        af = a.to(torch.int64) if a_is_t else int(a)
        bf = b.to(torch.int64) if b_is_t else int(b)

    if op_name == "rsqrt":
        return torch.rsqrt(af)
    if op_name == "add":
        return af + bf
    if op_name == "subtract":
        return af - bf
    if op_name == "multiply":
        return af * bf
    if op_name == "maximum":
        at = af if isinstance(af, torch.Tensor) else torch.full_like(bf, af)
        bt = bf if isinstance(bf, torch.Tensor) else torch.full_like(af, bf)
        return torch.maximum(at, bt)
    if op_name == "minimum":
        at = af if isinstance(af, torch.Tensor) else torch.full_like(bf, af)
        bt = bf if isinstance(bf, torch.Tensor) else torch.full_like(af, bf)
        return torch.minimum(at, bt)
    if op_name == "equal":
        return (af == bf).to(torch.float32 if use_f else torch.int32)
    if op_name == "not_equal":
        return (af != bf).to(torch.float32 if use_f else torch.int32)
    if op_name == "greater":
        return (af > bf).to(torch.float32 if use_f else torch.int32)
    if op_name == "greater_equal":
        return (af >= bf).to(torch.float32 if use_f else torch.int32)
    if op_name == "less":
        return (af < bf).to(torch.float32 if use_f else torch.int32)
    if op_name == "less_equal":
        return (af <= bf).to(torch.float32 if use_f else torch.int32)
    raise ValueError(f"unsupported op {op_name}")


def _unwrap_scalar_or_vec(opnd, ref_shape, *, require_f32_sbuf: bool = False):
    if isinstance(opnd, (SimTensor, AccessPattern)):
        t, dt = _read_val(opnd)
        if require_f32_sbuf:
            if dt is not F32:
                raise AssertionError(
                    f"ISA rule violation: tensor_scalar SBUF operand must be fp32, got {dt} shape={t.shape}"
                )
            if t.shape != (ref_shape[0], 1):
                raise AssertionError(
                    f"ISA rule violation: tensor_scalar SBUF operand must be ({ref_shape[0]}, 1), got {t.shape}"
                )
        if t.dim() == 2 and t.shape == (ref_shape[0], 1) and len(ref_shape) > 2:
            t = t.reshape((ref_shape[0],) + (1,) * (len(ref_shape) - 1))
        return t
    return opnd


# --------------------------------------------------------------------------------------------- Mock nki.language & nki.isa
class _Reg:
    def __init__(self):
        self.val: int = 0


def _build_mock_nki_modules():
    nl = types.ModuleType("nki.language")
    nl.float32 = F32
    nl.bfloat16 = BF16
    nl.float8_e4m3 = FP8
    nl.int32 = I32
    nl.uint32 = U32
    nl.uint16 = U16
    nl.uint8 = U8
    nl.sbuf = SBUF
    nl.psum = PSUM
    nl.shared_hbm = SHARED_HBM
    nl.private_hbm = PRIVATE_HBM
    for op in ("add", "subtract", "multiply", "maximum", "minimum",
               "equal", "not_equal", "greater", "greater_equal", "less", "less_equal",
               "bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift",
               "exp", "copy", "sigmoid", "silu", "square", "rsqrt", "softplus"):
        setattr(nl, op, op)

    def program_ndim():
        return 1 if _ctx()["shared"].nprog > 1 else 0

    def num_programs(axis=0):
        assert axis == 0
        return _ctx()["shared"].nprog

    def program_id(axis=0):
        assert axis == 0
        return _ctx()["pid"]

    def ndarray(shape, dtype, buffer=SBUF):
        shape = tuple(int(x) for x in shape)
        if buffer in (SBUF, PSUM):
            assert shape[0] <= 128, f"partition dim {shape[0]} > 128 for {buffer} shape {shape}"
        if buffer is PSUM:
            bpp = math.prod(shape[1:]) * dtype.nbytes
            if bpp > 2048:
                raise AssertionError(f"PSUM bank overflow: shape={shape} dtype={dtype} uses {bpp} B/part > 2048 B")
            _max_stat("max_psum_bytes_per_part", bpp)
        if buffer is SBUF and _ctx()["pid"] == 0:
            # every SBUF allocation of program 0, summed: an upper bound of the SBUF footprint (no buffer reuse)
            _bump("sbuf_alloc_bytes_per_part", math.prod(shape[1:]) * dtype.nbytes)
        if buffer is SHARED_HBM:
            c = _ctx()
            sh = c["shared"]
            idx = c["shared_alloc_idx"]
            c["shared_alloc_idx"] += 1
            with sh.shared_lock:
                while len(sh.shared_allocs) <= idx:
                    sh.shared_allocs.append(None)
                if sh.shared_allocs[idx] is None:
                    sh.shared_allocs[idx] = torch.zeros(shape, dtype=dtype.torch_dtype)
                raw = sh.shared_allocs[idx]
                assert tuple(raw.shape) == shape and raw.dtype == dtype.torch_dtype, (
                    f"B08 shared_hbm alloc mismatch across LNC2 cores: {raw.shape}/{raw.dtype} vs {shape}/{dtype}"
                )
            return SimTensor(raw, dtype, SHARED_HBM, _ctx()["loop_depth"])
        raw = torch.zeros(shape, dtype=dtype.torch_dtype)
        return SimTensor(raw, dtype, buffer, _ctx()["loop_depth"])

    def fori_loop(start, stop, body_fn):
        n_start = start.val if isinstance(start, _Reg) else int(start)
        n_stop = stop.val if isinstance(stop, _Reg) else int(stop)
        trips = max(0, n_stop - n_start)
        c = _ctx()
        sh = c["shared"]
        sh.loop_trips[c["pid"]].append(trips)
        if c["pid"] == 0:
            _bump("fori_loops", 1)
            _bump("fori_total_trips", trips)
        c["loop_depth"] += 1
        try:
            for i in range(n_start, n_stop):
                body_fn(i)
        finally:
            c["loop_depth"] -= 1

    nl.program_ndim = program_ndim
    nl.num_programs = num_programs
    nl.program_id = program_id
    nl.ndarray = ndarray
    nl.fori_loop = fori_loop

    nisa = types.ModuleType("nki.isa")
    nisa.engine = types.SimpleNamespace(vector="vector", scalar="scalar", tensor="tensor",
                                        sync="sync", gpsimd="gpsimd")
    nisa.dge_mode = types.SimpleNamespace(hwdge="hwdge", swdge="swdge", none="none")
    nisa.oob_mode = types.SimpleNamespace(error="error", skip="skip")
    nisa.reduce_cmd = types.SimpleNamespace(reset_reduce="reset_reduce", idle="idle")

    def register_alloc():
        return _Reg()

    def register_load(dst, src):
        dst.val = int(src.read_scalar())

    def memset(dst, value, engine=None):
        if isinstance(dst, SimTensor) and dst._raw.dim() >= 2 and dst._raw.stride(-1) != 1:
            raise AssertionError(
                f"Trainium2 silicon hazard: nisa.memset on non-unit-inner-stride tensor "
                f"(shape={dst.shape}, stride={dst._raw.stride()})"
            )
        dt = dst.dtype
        shape = dst.shape if isinstance(dst, SimTensor) else tuple(n for _, n in dst.pattern)
        if dt is U16:
            v = torch.full(shape, int(value) & 0xFFFF, dtype=torch.int64).to(torch.int16)
        elif dt is U32:
            v = torch.full(shape, int(value) & 0xFFFFFFFF, dtype=torch.int64).to(torch.int32)
        elif dt is I32:
            v = torch.full(shape, int(value), dtype=torch.int32)
        elif dt is FP8:
            v = torch.full(shape, float(value), dtype=torch.float32).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        else:
            v = torch.full(shape, float(value), dtype=dt.torch_dtype)
        dst.write_raw(v)

    def iota(dst, pattern, offset=0, channel_multiplier=0):
        P = dst.shape[0]
        p_vec = torch.arange(P, dtype=torch.int64) * int(channel_multiplier)
        free_shape = tuple(int(n) for _, n in pattern)
        free = torch.zeros(free_shape, dtype=torch.int64) + int(offset)
        for d, (s, n) in enumerate(pattern):
            v = torch.arange(int(n), dtype=torch.int64) * int(s)
            vs = [1] * len(free_shape)
            vs[d] = int(n)
            free = free + v.view(*vs)
        out = p_vec.view(P, *([1] * len(free_shape))) + free.unsqueeze(0)
        _write_val(dst, out.reshape(dst.shape))

    def dma_copy(dst, src, dge_mode=None, engine=None, oob_mode=None):
        if oob_mode == "skip":
            raise AssertionError("B07 violation: oob_mode.skip is forbidden!")
        _bump("dma_copy_calls", 1)
        val, sdt = _read_val(src)
        _write_val(dst, val, sdt)

    def tensor_copy(dst, src, engine=None):
        val, sdt = _read_val(src)
        _write_val(dst, val, sdt)

    def tensor_scalar(dst, data, op0, operand0, op1=None, operand1=None, reverse0=False, engine=None):
        d, ddt = _read_val(data)
        o0_bit = op0 in _BIT_OPS
        o1_bit = (op1 in _BIT_OPS) if op1 is not None else o0_bit
        if op1 is not None and (o0_bit != o1_bit):
            raise AssertionError(
                f"NKI ISA violation: tensor_scalar cannot mix arithmetic and bitwise/shift ops "
                f"(op0={op0}, op1={op1}); split into two tensor_scalar calls"
            )
        if o0_bit or o1_bit:
            assert dst.dtype is I32 and ddt is I32, f"B14 bit-op dtype violation: dst={dst.dtype}, data={ddt}"
        o0 = _unwrap_scalar_or_vec(operand0, d.shape, require_f32_sbuf=True)
        res = _apply_op(op0, o0, d) if reverse0 else _apply_op(op0, d, o0)
        if op1 is not None:
            o1 = _unwrap_scalar_or_vec(operand1, res.shape, require_f32_sbuf=True)
            res = _apply_op(op1, res, o1)
        _write_val(dst, res)

    def tensor_tensor(dst, data1, data2, op, engine=None):
        if ((isinstance(data1, SimTensor) and data1.buffer is PSUM)
                or (isinstance(data2, SimTensor) and data2.buffer is PSUM)):
            if isinstance(dst, SimTensor) and not dst._raw.is_contiguous():
                raise AssertionError(
                    f"Trainium2 silicon hazard: tensor_tensor with PSUM operand into non-contiguous SBUF slice "
                    f"(dst shape={dst.shape}, stride={dst._raw.stride()})"
                )
        a, adt = _read_val(data1)
        b, bdt = _read_val(data2)
        if op in _BIT_OPS:
            assert dst.dtype is I32 and adt is I32 and bdt is I32, (
                f"B14 bit-op dtype violation: dst={dst.dtype}, data1={adt}, data2={bdt}"
            )
        res = _apply_op(op, a, b)
        _write_val(dst, res)

    def scalar_tensor_tensor(dst, data, op0, operand0, op1, operand1, reverse1=False, engine=None):
        d, ddt = _read_val(data)
        o0_bit, o1_bit = (op0 in _BIT_OPS), (op1 in _BIT_OPS)
        if o0_bit != o1_bit:
            raise AssertionError(
                f"NKI ISA violation: scalar_tensor_tensor cannot mix arithmetic and bitwise ops "
                f"(op0={op0}, op1={op1})"
            )
        o0 = _unwrap_scalar_or_vec(operand0, d.shape, require_f32_sbuf=True)
        t = _apply_op(op0, d, o0)
        o1, _ = _read_val(operand1)
        res = _apply_op(op1, o1, t) if reverse1 else _apply_op(op1, t, o1)
        _write_val(dst, res)

    def tensor_reduce(dst, op, data, axis=1, negate=False):
        d, _ = _read_val(data)
        df = d.to(torch.float32)
        if op == "add":
            r = df.sum(dim=axis, keepdim=True)
        elif op == "maximum":
            r = df.max(dim=axis, keepdim=True).values
        elif op == "minimum":
            r = df.min(dim=axis, keepdim=True).values
        else:
            raise ValueError(op)
        if negate:
            r = -r
        _write_val(dst, r)

    def tensor_scalar_reduce(dst, data, op0, operand0, reduce_op, reduce_res):
        d, _ = _read_val(data)
        o0 = _unwrap_scalar_or_vec(operand0, d.shape, require_f32_sbuf=True)
        t = _apply_op(op0, d, o0)
        _write_val(dst, t)
        tf = t.to(torch.float32)
        if reduce_op == "add":
            rr = tf.sum(dim=-1, keepdim=True)
        elif reduce_op == "maximum":
            rr = tf.max(dim=-1, keepdim=True).values
        else:
            raise ValueError(reduce_op)
        _write_val(reduce_res, rr)

    def select_reduce(dst, predicate, on_true, on_false, reduce_res, reduce_cmd, reduce_op):
        pred, _ = _read_val(predicate)
        tr, _ = _read_val(on_true)
        tf = tr.to(torch.float32)
        of = float(on_false)
        res = torch.where(pred != 0, tf, torch.full_like(tf, of))
        _write_val(dst, res)
        if reduce_op == "maximum":
            rr = res.max(dim=-1, keepdim=True).values
        elif reduce_op == "add":
            rr = res.sum(dim=-1, keepdim=True)
        else:
            raise ValueError(reduce_op)
        _write_val(reduce_res, rr)

    def activation(dst, op, data, bias=None, scale=1.0, reduce_op=None, reduce_cmd=None, reduce_res=None, engine=None):
        assert op in ("exp", "copy", "sigmoid", "silu", "square", "rsqrt", "softplus"), (
            f"unsupported activation op {op}"
        )
        d, _ = _read_val(data)
        sc = _unwrap_scalar_or_vec(scale, d.shape, require_f32_sbuf=True)
        x = d.to(torch.float32) * (sc.to(torch.float32) if isinstance(sc, torch.Tensor) else float(sc))
        if bias is not None:
            b, _ = _read_val(bias)
            x = x + b.to(torch.float32)
        if op == "copy":
            y = x
        elif op == "exp":
            y = torch.exp(x)
        elif op == "sigmoid":
            y = torch.sigmoid(x)
        elif op == "silu":
            y = torch.nn.functional.silu(x)
        elif op == "square":
            y = x * x
        elif op == "rsqrt":
            y = torch.rsqrt(x)
        elif op == "softplus":
            y = torch.nn.functional.softplus(x)
        else:
            raise ValueError(op)
        if reduce_res is not None:
            assert reduce_op == "add"
            _write_val(reduce_res, y.sum(dim=-1, keepdim=True))
        _write_val(dst, y)

    def nc_matmul(dst, stationary, moving, accumulate=False):
        assert dst.buffer is PSUM, f"nc_matmul dst must be PSUM, got {dst.buffer}"
        if isinstance(moving, SimTensor) and moving.dtype is BF16:
            if moving.shape[-1] > 1 and moving.shape[-1] % 2 != 0:
                raise AssertionError(
                    f"Trainium2 silicon hazard: nc_matmul bf16 moving has odd width {moving.shape}"
                )
            if not moving._raw.is_contiguous() and moving._raw.storage_offset() % 2 != 0:
                raise AssertionError(
                    f"Trainium2 silicon hazard: nc_matmul bf16 moving has 2-byte-unaligned slice offset "
                    f"(shape={moving.shape}, offset={moving._raw.storage_offset()})"
                )
        if isinstance(dst, SimTensor) and dst.shape[-1] > 1 and dst.shape[-1] % 2 != 0:
            raise AssertionError(
                f"Trainium2 silicon hazard: nc_matmul PSUM dst has odd width {dst.shape}"
            )
        _bump("nc_matmul_calls", 1)
        st, sdt = _read_val(stationary)
        mv, mdt = _read_val(moving)
        if (sdt is F32) != (mdt is F32):
            raise AssertionError(
                f"nc_matmul: if one input is tfloat32/float32, both must be. "
                f"Got stationary={sdt.name}, moving={mdt.name}"
            )
        assert st.dim() == 2 and mv.dim() == 2 and st.shape[0] == mv.shape[0] <= 128, (st.shape, mv.shape)
        res = st.to(torch.float32).T @ mv.to(torch.float32)
        if accumulate:
            prev, _ = _read_val(dst)
            res = prev.to(torch.float32) + res
        _write_val(dst, res)

    def nc_transpose(dst, data, engine=None):
        assert dst.buffer is PSUM, f"nc_transpose dst must be PSUM, got {dst.buffer}"
        # B14 NCC_INLA001: bf16 PSUM transpose row stride must be even (4-byte aligned per partition row)!
        if dst.dtype is BF16 and dst._raw.stride(0) % 2 != 0:
            raise AssertionError(
                f"B14 NCC_INLA001 violation: bf16 PSUM transpose dst shape={dst.shape} stride={dst._raw.stride()} has odd row stride"
            )
        _bump("nc_transpose_calls", 1)
        d, sdt = _read_val(data)
        assert sdt is not FP8, "ISA rule: nc_transpose does not accept float8_e4m3; cast via activation(op=nl.copy) first"
        assert d.dim() == 2 and d.shape[0] <= 128 and d.shape[1] <= 128, d.shape
        _write_val(dst, d.T.contiguous(), sdt)

    def topk(val_dst, idx_dst, src, n, sorted=False):
        _bump("topk_calls", 1)
        s, sdt = _read_val(src)
        assert sdt is BF16, f"nisa.topk requires bf16 src, got {sdt}"
        P, w = s.shape
        assert P % 16 == 0 and 16 * w == int(n), f"nisa.topk shape {s.shape} vs n={n}"
        K = val_dst.shape[1]
        assert K % 16 == 0 and idx_dst.shape == (P, K), (val_dst.shape, idx_dst.shape)
        kc = K // 16
        ng = P // 16
        # Snake order: for group g, snake index i = 16*c + p -> s[16*g + p, c]
        s_g = s.reshape(ng, 16, w).permute(0, 2, 1).reshape(ng, 16 * w)  # [ng, n]
        # Exact bf16 comparison via fp32 values
        vals, idx = torch.topk(s_g.to(torch.float32), k=K, dim=1, largest=True, sorted=True)
        # Write back in Layout-A: rank j = 16*c + p -> [16*g + p, c] (only columns 0..kc-1 are defined)
        if not sorted and TOPK_UNSORTED["shuffle"]:  # sorted=False promises the set only: return it in any order
            gen = torch.Generator().manual_seed(TOPK_UNSORTED["seed"] + TOPK_UNSORTED["calls"])
            TOPK_UNSORTED["calls"] += 1
            perm = torch.argsort(torch.rand(ng, K, generator=gen), dim=1)
            vals, idx = vals.gather(1, perm), idx.gather(1, perm)
        v_a = vals.to(torch.bfloat16).reshape(ng, kc, 16).permute(0, 2, 1).reshape(P, kc)
        i_a = idx.to(torch.int32).reshape(ng, kc, 16).permute(0, 2, 1).reshape(P, kc)
        val_dst[:, 0:kc].write_raw(v_a)
        idx_dst[:, 0:kc].write_raw(i_a)

    def tensor_copy_predicated(dst, src, predicate, reverse_pred=False, engine=None):
        """dst = src where predicate != 0 (== 0 with reverse_pred), else dst unchanged (bits: src and dst share a
        dtype)."""
        s_v, sdt = _read_val(src)
        p_v, pdt = _read_val(predicate)
        d_v, ddt = _read_val(dst)
        assert sdt.nbytes == ddt.nbytes and sdt.torch_dtype == ddt.torch_dtype, (
            f"tensor_copy_predicated: src {sdt} vs dst {ddt}")
        assert pdt in (U8, U16, U32, I32, F32, BF16), f"tensor_copy_predicated: predicate dtype {pdt}"
        assert tuple(s_v.shape) == tuple(d_v.shape) == tuple(p_v.shape), (
            f"tensor_copy_predicated shapes: src={tuple(s_v.shape)} dst={tuple(d_v.shape)} pred={tuple(p_v.shape)}")
        m = (p_v != 0) if not reverse_pred else (p_v == 0)
        dst.write_raw(torch.where(m, s_v, d_v))

    def nc_n_gather(dst, data, indices):
        _bump("nc_n_gather_calls", 1)
        d, ddt = _read_val(data)
        idx = indices.read_i64()
        # B01 + B02 strict checks!
        if d.shape[1] > 2048:
            raise AssertionError(f"B01 violation: nc_n_gather src width {d.shape[1]} > 2048")
        if d.shape[0] != 128 or idx.shape[0] != 128 or dst.shape[0] != 128:
            raise AssertionError(
                f"B02 violation: nc_n_gather requires P=128, got data={d.shape} idx={idx.shape} dst={dst.shape}"
            )
        if idx.numel() > 0:
            mn, mx = int(idx.min().item()), int(idx.max().item())
            if mn < 0 or mx >= d.shape[1]:
                raise AssertionError(f"nc_n_gather OOB index [{mn}, {mx}] vs width {d.shape[1]}")
        out = torch.gather(d, 1, idx)
        _write_val(dst, out, ddt)

    def sendrecv(src, dst, send_to_rank, recv_from_rank, pipe_id=0):
        c = _ctx()
        sh = c["shared"]
        pid = c["pid"]
        val, sdt = _read_val(src)
        sh.send_slots[(pid, int(send_to_rank), int(pipe_id))] = (val.clone(), sdt)
        sh.barrier.wait()
        rval, rsdt = sh.send_slots[(int(recv_from_rank), pid, int(pipe_id))]
        _write_val(dst, rval, rsdt)
        sh.barrier.wait()

    def reciprocal(dst, data, engine=None):
        d, _ = _read_val(data)
        _write_val(dst, 1.0 / d.to(torch.float32))

    def core_barrier(data, cores=(0, 1)):
        sh = _ctx()["shared"]
        if sh.nprog > 1:
            sh.barrier.wait()

    nisa.register_alloc = register_alloc
    nisa.register_load = register_load
    nisa.memset = memset
    nisa.iota = iota
    nisa.dma_copy = dma_copy
    nisa.tensor_copy = tensor_copy
    nisa.tensor_copy_predicated = tensor_copy_predicated
    nisa.tensor_scalar = tensor_scalar
    nisa.tensor_tensor = tensor_tensor
    nisa.scalar_tensor_tensor = scalar_tensor_tensor
    nisa.tensor_reduce = tensor_reduce
    nisa.tensor_scalar_reduce = tensor_scalar_reduce
    nisa.select_reduce = select_reduce
    nisa.activation = activation
    nisa.reciprocal = reciprocal
    nisa.nc_matmul = nc_matmul
    nisa.nc_transpose = nc_transpose
    nisa.topk = topk
    nisa.nc_n_gather = nc_n_gather
    nisa.sendrecv = sendrecv
    nisa.core_barrier = core_barrier

    nki_pkg = types.ModuleType("nki")
    nki_pkg.isa = nisa
    nki_pkg.language = nl
    return nki_pkg, nisa, nl


OPS_PKG = "merlin.serving.qwen3_8_flash_next.neuron.ops"


def ops_import_snapshot(pkg_name: str = OPS_PKG) -> tuple:
    """What `ops_import_restore` puts back: the package's attributes and the loaded module names. Take it before a
    fixture imports kernels under the mock `nki` (`_build_mock_nki_modules` installed in `sys.modules`)."""
    pkg = importlib.import_module(pkg_name)
    return pkg, dict(vars(pkg)), set(sys.modules)


def ops_import_restore(snap: tuple) -> None:
    """After a mock-nki fixture's own `sys.modules` restore: drop every `<pkg>.*` module first imported since
    `ops_import_snapshot`, delete the package attributes added since and put back the ones that changed. An import
    also binds the module as an attribute of its package, and `from <pkg> import <mod>` reads that attribute, not
    `sys.modules`: without this every later test in the process gets the mock-bound kernel module (plan 152's
    test-order leak: "'_thread._local' object has no attribute 'ctx'" at `program_ndim` under the real simulator)."""
    pkg, attrs, mods = snap
    for k in [k for k in sys.modules if k.startswith(pkg.__name__ + ".") and k not in mods]:
        del sys.modules[k]
    now = vars(pkg)
    for k in [k for k in now if k not in attrs]:
        delattr(pkg, k)
    for k, v in attrs.items():
        if k not in now or now[k] is not v:
            setattr(pkg, k, v)


def snapshot_package(pkg: str):
    """Take before a fixture imports `pkg`'s kernel modules under the mock `nki` (and hand to `restore_package`).

    Importing `pkg.X` binds the module as the attribute `X` of `pkg`, and restoring `sys.modules` afterwards does not
    undo that. A later `from pkg import X` (a test's lazy import, an op's `from . import X`) reads the attribute, so
    without the restore it gets the mock-bound kernels, whose `nl.program_ndim()` and the like then fail on the real
    simulator ('_thread._local' object has no attribute 'ctx')."""
    mod = importlib.import_module(pkg)
    return mod, dict(vars(mod)), set(sys.modules)


def restore_package(snap) -> None:
    """After the fixture's own `sys.modules` restore: drop the package's modules first loaded since `snapshot_package`
    and put the package's attributes back as they were."""
    mod, attrs, loaded = snap
    prefix = mod.__name__ + "."
    for k in set(sys.modules) - loaded:
        if k.startswith(prefix):
            sys.modules.pop(k, None)
    for name in set(vars(mod)) - set(attrs):
        delattr(mod, name)
    for name, val in attrs.items():
        if vars(mod).get(name) is not val:
            setattr(mod, name, val)


# --------------------------------------------------------------------------------------------- Loader & Runner
_LOADED_MODS: dict[str, types.ModuleType] = {}


def load_nki_module(filename: str):
    """Import any `neuron/ops/<filename>` bound against our faithful CPU NKI-ISA verifier."""
    if filename in _LOADED_MODS:
        return _LOADED_MODS[filename]
    nki_pkg, nisa, nl = _build_mock_nki_modules()
    saved = {k: sys.modules.get(k) for k in ("nki", "nki.isa", "nki.language")}
    sys.modules["nki"] = nki_pkg
    sys.modules["nki.isa"] = nisa
    sys.modules["nki.language"] = nl
    try:
        path = Path(__file__).resolve().parents[1] / "ops" / filename
        mod_name = f"_{Path(filename).stem}_cpu_sim"
        spec = importlib.util.spec_from_file_location(mod_name, str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod  # a kernel file outside the package imports its sibling by this name
        spec.loader.exec_module(mod)
        _LOADED_MODS[filename] = mod
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def load_v2_nki_module():
    """Import `qsa_prefill_v2_nki.py` bound against our faithful CPU NKI-ISA verifier."""
    return load_nki_module("qsa_prefill_v2_nki.py")


def load_v2_pair_nki_module():
    """Import plan 104's `qsa_prefill_v2_pair_nki.py` (it reuses `qsa_prefill_v2_nki.py`'s helpers: loaded first)."""
    load_v2_nki_module()
    return load_nki_module("qsa_prefill_v2_pair_nki.py")


def run_nki_lnc2(fn, *torch_args, nprog: int = 2, return_stats: bool = False):
    """Execute a NKI kernel function across `nprog` synchronized threads (LNC2), checking ALL SDK 2.33 invariants."""
    sim_args = [
        SimTensor(a.detach().cpu().contiguous(), _TORCH_TO_DTYPE[a.dtype], SHARED_HBM)
        for a in torch_args
    ]
    sh = _SharedRun(nprog=nprog, barrier=threading.Barrier(nprog))
    results = [None] * nprog
    errors = [None] * nprog

    def worker(pid: int):
        _TLS.ctx = {"pid": pid, "shared": sh, "shared_alloc_idx": 0, "loop_depth": 0}
        try:
            results[pid] = fn(*sim_args)
        except BaseException as exc:  # noqa: BLE001
            errors[pid] = exc

    if nprog == 1:
        worker(0)
    else:
        threads = [threading.Thread(target=worker, args=(p,)) for p in range(nprog)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    for p, err in enumerate(errors):
        if err is not None:
            raise RuntimeError(f"LNC2 pid={p} failed: {err}") from err

    # B08 strict check: identical fori_loop trip count sequence on pid 0 and pid 1!
    if nprog == 2 and sh.loop_trips[0] != sh.loop_trips[1]:
        raise AssertionError(
            f"B08 violation: divergent LNC2 fori_loop trip counts! "
            f"pid0={sh.loop_trips[0]} vs pid1={sh.loop_trips[1]}"
        )

    res0 = results[0]
    if isinstance(res0, tuple):
        out = tuple(r._raw.clone() for r in res0)
    else:
        out = res0._raw.clone()
    if return_stats:
        return out, dict(sh.stats, loop_trips=list(sh.loop_trips[0]))
    return out


def load_v27_nki_module():
    """Import `qsa_prefill_v27_nki.py` bound against our faithful CPU NKI-ISA verifier."""
    return load_nki_module("qsa_prefill_v27_nki.py")


def load_back_stq_nki_module():
    """Import plan 138's `qsa_back_stq_nki.py` (it reuses `qsa_prefill_v2_nki.py`'s constants: loaded first)."""
    load_v2_nki_module()
    return load_nki_module("qsa_back_stq_nki.py")


@contextlib.contextmanager
def topk_unsorted_shuffle(seed: int = 0):
    """Within the block, every `nisa.topk(sorted=False)` returns its top-K in a seeded random order per row."""
    prev = dict(TOPK_UNSORTED)
    TOPK_UNSORTED.update(shuffle=True, seed=int(seed), calls=0)
    try:
        yield
    finally:
        TOPK_UNSORTED.update(prev)


def make_v27_cpu_kernels(nprog: int = 2, stats_log: list | None = None) -> dict:
    """Build a `kernels=` dict compatible with `qsa_prefill_v27` executing all V2.7 + V2.6 hybrid NKI kernels via NkiCpuVerifier."""
    mod_v2 = load_v2_nki_module()
    mod = load_v27_nki_module()
    pair = load_v2_pair_nki_module()
    stq = load_back_stq_nki_module()
    mapping = {
        "scores_topk": mod.qsa_prefill_v27_scores_topk,
        "v2_scores_topk": mod_v2.qsa_prefill_v2_scores_topk,
        "count_emit": mod_v2.qsa_prefill_v2_count_emit,
        "v2_union_prep": mod_v2.qsa_prefill_v2_union_prep,
        "v2_union_prep_fast": pair.qsa_prefill_v2_union_prep_fast,  # plan 104's pair trim
        "v2_union_prep_fb": pair.qsa_prefill_v2_union_prep_fb,
        "v2_union_plan": mod_v2.qsa_prefill_v2_union_plan,
        "v2_union_attn_stq": stq.qsa_prefill_v2_union_attn_stq,  # plan 138: the union back's K_ATTN_V2
        "sel_to_gb": mod.qsa_pf_sel_to_gb_s2,
        "masked_chunk": mod.qsa_pf_masked_chunk_s2,
        "pack_olm": mod.qsa_pf_pack_olm_s2,
        "pack_olm_rows": mod.qsa_pf_pack_olm_rows_s2,
        "merge_gate_a2a": mod.qsa_pf_merge_gate_a2a_s2,
        "merge_gate_a2a_scaled": mod.qsa_pf_merge_gate_a2a_scaled_s2,
    }

    def _wrap(name, fn):
        def call(*args):
            out, st = run_nki_lnc2(fn, *args, nprog=nprog, return_stats=True)
            if stats_log is not None:
                stats_log.append((name, st))
            return out
        return call

    return {k: _wrap(k, fn) for k, fn in mapping.items()}


def make_v2_cpu_kernels(nprog: int = 2, stats_log: list | None = None) -> dict:
    """Build a `kernels=` dict compatible with `qsa_prefill_v2` executing the real NKI kernels via NkiCpuVerifier."""
    mod = load_v2_nki_module()
    pair = load_v2_pair_nki_module()
    stq = load_back_stq_nki_module()
    mapping = {
        "scores_topk": mod.qsa_prefill_v2_scores_topk,
        "count_emit": mod.qsa_prefill_v2_count_emit,
        "union_prep": mod.qsa_prefill_v2_union_prep,
        "union_prep_fast": pair.qsa_prefill_v2_union_prep_fast,  # plan 104's pair trim
        "union_prep_fb": pair.qsa_prefill_v2_union_prep_fb,
        "union_plan": mod.qsa_prefill_v2_union_plan,
        "union_attn": mod.qsa_prefill_v2_union_attn,  # rev 8: the stq revision's reference
        "union_attn_stq": stq.qsa_prefill_v2_union_attn_stq,  # plan 138: the union back's K_ATTN_V2
    }

    def _wrap(name, fn):
        def call(*args):
            out, st = run_nki_lnc2(fn, *args, nprog=nprog, return_stats=True)
            if stats_log is not None:
                stats_log.append((name, st))
            return out
        return call

    return {k: _wrap(k, fn) for k, fn in mapping.items()}
