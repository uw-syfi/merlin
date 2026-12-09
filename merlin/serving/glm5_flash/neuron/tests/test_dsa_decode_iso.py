"""The row-position-independent DSA decode attention (`dsa_decode_nki.dsa_decode_tkg_iso`, `dsa.decode_iso_kernel`):
the latency layout's attention at R > 1 rows, under the NKI CPU simulator (NKI_SIMULATOR=1) and BIRSim, at its 2 heads
per rank (TP32) and 2 / 4 / 6 rows.

(a) every row's o_lat is bitwise the same at every position of the call (alone, padding mates as the engine pads) and
    with other batch mates, and as accurate as the production kernel against the fp32 token-set reference;
(b) its fp32 softmax denominators (the statistics output, a test-only `lse` build of each arm) are bitwise the same at
    every position, while the production kernel's move with the row's program-local index (the effect iso removes;
    the bf16 rounding of o_lat absorbs it at these sizes, device j13 did not);
(c) its instruction stream is the production entry's plus the tail's own sum, per softmax group;
(d) `dsa_forward(decode_kernel=)` routes the NKI decode front's attention to the given kernel; the iso kernel is not
    registered at import (the default paths' kernel numbering is unchanged);
(e) neuronx-cc + BIRSim: the compiled iso kernel's rows bitwise alone vs in place, as accurate as the simulator's.

    python3 -m pytest -q merlin/serving/glm5_flash/neuron/tests/test_dsa_decode_iso.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections import Counter

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("nki")
pytest.importorskip("libtorch_neuronx_lite")

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402
from merlin.serving.glm5_flash.neuron.ops import dsa_decode_nki as K  # noqa: E402
from merlin.serving.glm5_flash.neuron.tests.test_dsa_decode_nki import (  # noqa: E402
    _Count, _synthetic_weights, random_selection, token_set_reference)

HL = 2  # heads per rank of the latency layout (TP32)


def rows(B, seed, S=None, Cmax=4096):
    """q_lat [B, 2, 512], a random cache, rows at every pos % 4 phase near the end, slots 1..B, a selection per row."""
    g = torch.Generator().manual_seed(seed)
    S = S or B + 1
    lat = torch.randn(S, Cmax, dsa.KV_LORA, generator=g).to(torch.bfloat16)
    q = (torch.randn(B, HL, dsa.KV_LORA, generator=g) * 0.06).to(torch.bfloat16)
    pos = torch.tensor([Cmax - 1 - 7 * b for b in range(B)], dtype=torch.int32)
    slots = torch.tensor([1 + b for b in range(B)], dtype=torch.int32)
    return q, lat, slots, pos, random_selection(pos, Cmax // dsa.KPOOL, seed + 1)


def args(q, lat, slots, pos, m):
    return dsa.decode_kernel_args(q, lat, slots, dsa.compact_pools(m)[0], pos)


def alone(q, slots, pos, m, b, at):
    """Row b at position `at`, every other row a padding row (zero q, slot 0, pos 0, no selection: the engine's)."""
    q1, s1, p1, m1 = torch.zeros_like(q), torch.zeros_like(slots), torch.zeros_like(pos), torch.zeros_like(m)
    q1[at], s1[at], p1[at], m1[at] = q[b], slots[b], pos[b], m[b]
    return q1, s1, p1, m1


def bits(t):
    t = t.contiguous()
    return t.view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def rel(a, b) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm())


def _lse(iso: bool):
    """A test-only build of the production arm (iso False) or the iso arm with the statistics output."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    def kernel(q_lat, lat_rows, idxT, orow, bias):
        return K._decode(q_lat, lat_rows, idxT, orow, bias, flip=True, sgroup=K.GROUP_MAX, rev="test", lse=True,
                         iso=iso)

    kernel.__name__ = kernel.__qualname__ = f"dsa_decode_test_lse_{'iso' if iso else 'k1'}"
    return wrap_nki(nki.jit(kernel))


@pytest.mark.parametrize("B", [2, 4, 6])
def test_iso_rows_bitwise_at_every_position(B):
    q, lat, slots, pos, m = rows(B, 300 + B)
    iso = dsa.decode_iso_kernel()
    o = iso[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))
    ref = token_set_reference(q, lat, slots, m, pos)
    prod = dsa._DECODE_ATTN[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))
    err, perr = rel(o, ref), rel(prod, ref)
    assert err <= 5e-3 and err <= 1.5 * perr + 1e-4, (err, perr)
    for b in range(B):
        for at in range(B):
            a = alone(q, slots, pos, m, b, at)
            assert torch.equal(bits(iso[dsa.DECODE_PROGS](*args(a[0], lat, *a[1:]))[at]), bits(o[b])), (b, at)
    q2, _, _, _, m2 = rows(B, 900 + B)  # other batch mates (row 0 kept)
    q2[0], m2[0] = q[0], m[0]
    o2 = iso[dsa.DECODE_PROGS](*args(q2, lat, slots, pos, m2))
    assert torch.equal(bits(o2[0]), bits(o[0]))


@pytest.mark.parametrize("B", [4, 6])
def test_iso_denominators_fp32_independent_of_position(B):
    q, lat, slots, pos, m = rows(B, 300 + B)
    k_iso, k_prod = _lse(True), _lse(False)
    o_i, st_i = k_iso[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))
    o_p, st_p = k_prod[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))
    assert torch.equal(bits(o_i), bits(dsa.decode_iso_kernel()[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))))
    assert torch.equal(bits(o_p), bits(dsa._DECODE_ATTN[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))))
    moved = 0
    for b in range(B):
        for at in range(B):
            a = alone(q, slots, pos, m, b, at)
            _, si = k_iso[dsa.DECODE_PROGS](*args(a[0], lat, *a[1:]))
            _, sp = k_prod[dsa.DECODE_PROGS](*args(a[0], lat, *a[1:]))
            c0, c1 = at * HL, b * HL
            assert torch.equal(bits(si[:, c0:c0 + HL]), bits(st_i[:, c1:c1 + HL])), (b, at)
            moved += not torch.equal(bits(sp[1, c0:c0 + HL]), bits(st_p[1, c1:c1 + HL]))
    assert moved > 0  # the production kernel's denominators depend on the row's program-local index


def _calls(caller, a):
    seen = []
    import nki.isa as nisa
    import nki.language as nl

    names = ("tensor_copy", "tensor_tensor", "memset", "nc_matmul", "tensor_reduce", "reciprocal", "activation",
             "nc_transpose", "dma_copy")
    real = {n: getattr(nisa, n) for n in names}
    real_nd = nl.ndarray
    me = threading.get_ident

    def spy(n):
        def f(*x, **kw):
            seen.append((me(), n))
            return real[n](*x, **kw)
        return f
    try:
        for n in names:
            setattr(nisa, n, spy(n))
        nl.ndarray = lambda *x, **kw: seen.append((me(), "ndarray")) or real_nd(*x, **kw)
        caller[dsa.DECODE_PROGS](*a)
    finally:
        for n in names:
            setattr(nisa, n, real[n])
        nl.ndarray = real_nd
    per = {}
    for t, n in seen:
        per.setdefault(t, []).append(n)
    return list(per.values())


@pytest.mark.parametrize("B,Hl", [(4, 2), (32, 8)])
def test_iso_instruction_stream_is_production_plus_the_tail_sum(B, Hl):
    q, lat, slots, pos, m = rows(B, 40 + B)
    q = (torch.randn(B, Hl, dsa.KV_LORA, generator=torch.Generator().manual_seed(B)) * 0.06).to(torch.bfloat16)
    a = args(q, lat, slots, pos, m)
    prod, iso = _calls(dsa._DECODE_ATTN, a), _calls(dsa.decode_iso_kernel(), a)
    groups = (B // dsa.DECODE_PROGS) // min(B // dsa.DECODE_PROGS, K.GROUP_MAX)
    # per group: et + its copy + the tail memset, 3 tparts + the split's tmp, the split (2 copies, 2 subtracts), 3 matmuls
    want = Counter({"ndarray": 5, "tensor_copy": 3, "memset": 1, "tensor_tensor": 2, "nc_matmul": 3})
    for p, i in zip(prod, iso):
        extra, j = [], 0
        for n in i:  # iso's stream holds production's in order; the rest is the insertion
            if j < len(p) and n == p[j]:
                j += 1
            else:
                extra.append(n)
        assert j == len(p) and Counter(extra) == Counter({k: v * groups for k, v in want.items()}), Counter(extra)


def test_dsa_forward_routes_the_decode_kernel(monkeypatch):
    w = _synthetic_weights()
    B, S, Cmax, C = 4, 6, 4608, 4096
    cache = {k: (torch.randn(v.shape) * 0.5).to(v.dtype) for k, v in dsa.new_cache(S, Cmax, pooled=True).items()}
    log = []
    monkeypatch.setattr(dsa, "_DECODE_ATTN", _Count(dsa._DECODE_ATTN, "attn", log))
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    slots, start, nv = i32([1, 2, 3, 0]), i32([4000, 3, 2051, 0]), i32([1, 1, 1, 0])
    x = torch.randn(B, 1, dsa.HIDDEN).to(torch.bfloat16)
    pre = {k: v.clone() for k, v in cache.items()}
    iso = _Count(dsa.decode_iso_kernel(), "iso", log)
    y = dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], slots, start, nv, C, pk=cache["pk"],
                        decode_kernel=iso)
    assert [n for n, *_ in log] == ["iso"] and bool(y.float().isfinite().all()), log
    log.clear()
    cache = pre
    y0 = dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], slots, start, nv, C, pk=cache["pk"])
    assert [n for n, *_ in log] == ["attn"], log
    assert rel(y, y0) <= 1e-2


def test_iso_kernel_is_built_on_first_use_only():
    code = ("import os; os.environ['NKI_SIMULATOR'] = '1'\n"
            "from libtorch_neuronx_lite.nki.nki_hop import kernel_registry as r\n"
            "from merlin.serving.glm5_flash.neuron.ops import dsa\n"
            "n = len(r.funcs); assert dsa._DECODE_ISO is None\n"
            "k = dsa.decode_iso_kernel(); assert k is dsa.decode_iso_kernel() and len(r.funcs) == n + 1\n"
            "print('LAZY_OK')\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert "LAZY_OK" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]


def test_birsim_rows_bitwise_alone():
    pytest.importorskip("neuronxcc")
    import ml_dtypes
    import numpy as np

    from merlin.serving.glm5_flash.sim.birsim import birsim_run, has_birsim

    if not has_birsim():
        pytest.skip("nki / neuronx-cc BIRSim not installed on this host")
    B = 4
    q, lat, slots, pos, m = rows(B, 304)
    names = ("q_lat", "lat_rows", "idxT", "orow", "bias")

    def run(a):
        ins = {n: (t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16) if t.dtype == torch.bfloat16
                   else t.contiguous().numpy()) for n, t in zip(names, a)}
        o = np.ascontiguousarray(np.asarray(birsim_run(K.dsa_decode_tkg_iso, 2, ins)))
        return torch.from_numpy(o.view(np.int16).copy()).view(torch.bfloat16).reshape(B, HL, dsa.KV_LORA)

    o = run(args(q, lat, slots, pos, m))
    sim = dsa.decode_iso_kernel()[dsa.DECODE_PROGS](*args(q, lat, slots, pos, m))
    ref = token_set_reference(q, lat, slots, m, pos)
    assert rel(o, ref) <= 5e-3 and rel(o, sim) <= 1e-2, (rel(o, ref), rel(o, sim))
    for b, at in ((1, 0), (3, 2), (0, 3)):  # rows 1 and 3 at other program-local indices (device j13's rows)
        a = alone(q, slots, pos, m, b, at)
        assert torch.equal(bits(run(args(a[0], lat, *a[1:]))[at]), bits(o[b])), (b, at)
