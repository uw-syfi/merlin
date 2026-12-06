"""CPU tests (no device) of the round-8 sparse DSA decode attention: the NKI kernel `ops/dsa_decode_nki.dsa_decode_tkg`
and its torch path `dsa.compact_pools` / `dsa.decode_kernel_args` / `dsa.mla_attention_decode` / `dsa.dsa_forward`
(default attn="auto"). The kernel and the compaction run through the production `dsa._DECODE_ATTN[2]` /
`dsa._NONZERO[2]` calls (`wrap_nki` on the LNC2 grid) under the NKI CPU simulator (NKI_SIMULATOR=1); the compile tests
run neuronx-cc (NKI -> BIR -> NEFF for trn2, LNC2) and BIRSim on the compiled program, without executing anything on a
device.

    python3 -m pytest -q glmflash/neuron/tests/test_dsa_decode_nki.py

(a) compaction: `compact_pools` equals torch nonzero (ascending pool ids, -1 pads, counts) on random, empty, full and
    top-512-of-2304 masks, B 1 (padded to 2) / 8 / 16 / 32, P 512 / 1664 / 2304 and a P that is not a multiple of 128;
(b) kernel arguments: `decode_kernel_args` equals an explicit per-row construction (gathered rows, open pool, mask);
    the adversarial index test (slots 0 and S-1, the last pool, counts 0 and 512, pos 0 and Cmax-1, C < Cmax): every
    gathered id lies in [0, S * Cmax/4), the kernel runs on them; `lat_rows` is the cache itself (shared storage);
(c) the kernel alone against an fp32 reference over the exact token set (random data), B 2 / 8 / 16 / 32, and the odd /
    chunked B of `mla_attention_decode` (B 1, B 34 = 32 + 2);
(d) real weights (layer 3, TP ranks 0 and 7 of 8): `dsa_forward` default (the kernel) against attn="dense" (the control)
    on identical inputs: identical scores and pool selections; the attention output against the fp32 dense
    `mla_attention` and the fp32 `mla_attention_sparse` over the same selection, rel err <= 2e-2, for B 1 / 8 / 16 and
    C 2048 / 4096 / 8192 / 9216 (Cmax 9216), rows at every pos % 4 phase, a fresh slot (pos 0-3), < 512 visible pools
    at C > 2048, padded rows and stale random cache contents beyond every position; one JSON row per case in
    logs/dsa/decode_nki.jsonl (or $GLM_DSA_DECODE_ROWS);
(e) activation: the production decode call (engine arguments, T == 1, pk) invokes the compaction and the kernel once each
    and never reads lat[slots][:, :C]; a prefill call (T > 1) invokes neither; attn="dense" keeps the dense decode;
(f) NEFF compile + BIRSim (+ neuronx-cc perf-sim) of the kernel at B 8 / 16 and P 512 / 2304 against the fp32 reference,
    the per-call span recorded; the compaction compiled to a NEFF (+ perf-sim) at the same shapes (BIRSim aborts on
    nkilib's own uninitialized staging-tile reads, NCC_ISIM019, so its values are checked in (a));
(g) the DMA rule (HANDOFF safeguard): every runtime-offset DMA the kernel issues, recorded at trace time in the simulator,
    is either the [128, 1] int32 vector-offset gather or the [1, 1] int32 scalar-offset HWDGE read, both from the 2-D
    [S * Cmax/4, 2048] view with indirect_dim 0 and a two-level pattern with a non-zero partition step inside one row;
    Bp open-pool reads and 4 Bp gathers per program; no runtime-offset write; no compute instruction at a runtime
    offset; no dma_transpose.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# Before anything imports the lite runtime: CPU simulation of NKI calls, the trn2 / LNC2 target from the environment
# (never from the Neuron runtime, which would open a device).
os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from merlin.serving.glm5_flash.neuron.ops import dsa  # noqa: E402

TOL = 2e-2
ROOT = Path(__file__).resolve().parents[5]
OUT = Path(os.environ.get("GLM_DSA_DECODE_ROWS", ROOT / "logs/dsa/decode_nki.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
NEG = -1.0e30


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_dsa_decode_nki", kernel="dsa_decode_tkg")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _rel(a, b) -> float:
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


# --------------------------------------------------------------------------------------------- shared inputs


def random_selection(pos, P: int, seed: int):
    """[B, P] bool pool masks with the selection's shape: every visible pool when <= 512 are visible, else a random 512
    of the visible pools (the kernel does not care how they were chosen)."""
    g = torch.Generator().manual_seed(seed)
    B = pos.shape[0]
    m = torch.zeros(B, P, dtype=torch.bool)
    for b in range(B):
        nvis = min(P, (int(pos[b]) + 1) // dsa.KPOOL)
        if nvis <= dsa.TOPK_POOLS:
            m[b, :nvis] = True
        else:
            m[b, torch.randperm(nvis, generator=g)[:dsa.TOPK_POOLS]] = True
    return m


def token_set_reference(q_lat, lat, slots, poolsel, pos):
    """fp32 absorbed attention of q_lat [B, Hl, 512] over the exact token set (selected pools x4 + the open pool's
    tokens <= pos) gathered with plain indexing -> o_lat [B, Hl, 512] fp32."""
    B = q_lat.shape[0]
    out = torch.zeros(B, q_lat.shape[1], dsa.KV_LORA)
    for b in range(B):
        s, p = int(slots[b]), int(pos[b])
        toks = [4 * int(j) + i for j in torch.nonzero(poolsel[b]).flatten() for i in range(4)]
        toks += list(range((p + 1) // 4 * 4, p + 1))
        keys = lat[s, toks].float()
        out[b] = torch.softmax(q_lat[b].float() @ keys.t(), -1) @ keys
    return out


def decode_case(B: int, S: int, Cmax: int, C: int, seed: int, extra_pos=()):
    """Random q_lat, a stale random cache, positions in [0, C) (the extra ones first), distinct slots 1..B (rows beyond
    S - 1 reuse slots), a selection per row."""
    g = torch.Generator().manual_seed(seed)
    lat = torch.randn(S, Cmax, dsa.KV_LORA, generator=g).to(torch.bfloat16)
    q_lat = (torch.randn(B, 8, dsa.KV_LORA, generator=g) * 0.06).to(torch.bfloat16)
    pos = list(extra_pos)[:B]
    while len(pos) < B:
        pos.append(int(torch.randint(0, C, (1,), generator=g)))
    pos = torch.tensor(pos, dtype=torch.int32)
    slots = torch.tensor([1 + b % (S - 1) for b in range(B)], dtype=torch.int32)
    return q_lat, lat, slots, pos, random_selection(pos, C // dsa.KPOOL, seed + 1)


# --------------------------------------------------------------------------------------------- (a) compaction


@pytest.mark.parametrize("B,P,kind", [(1, 512, "visible"), (8, 2304, "top512"), (16, 2304, "top512"), (8, 512, "full"),
                                      (16, 1664, "random"), (32, 2304, "top512"), (8, 2048, "empty"),
                                      (6, 600, "random")])
def test_compact_pools_matches_nonzero(B, P, kind):
    g = torch.Generator().manual_seed(B * 1000 + P)
    if kind == "top512":
        m = random_selection(torch.full((B,), 4 * P - 1, dtype=torch.int32), P, B)
    elif kind == "visible":
        m = random_selection(torch.tensor([1203 + 7 * b for b in range(B)], dtype=torch.int32), P, B)
    elif kind == "full":
        m = torch.ones(B, P, dtype=torch.bool)
    elif kind == "empty":
        m = torch.zeros(B, P, dtype=torch.bool)
    else:
        m = torch.rand(B, P, generator=g) < (dsa.TOPK_POOLS / P) * 0.9
    sel, cnt = dsa.compact_pools(m)
    assert sel.shape == (B, dsa.TOPK_POOLS) and cnt.shape == (B,)
    for b in range(B):
        nz = torch.nonzero(m[b]).flatten()[:dsa.TOPK_POOLS]
        exp = torch.full((dsa.TOPK_POOLS,), -1, dtype=torch.int64)
        exp[:len(nz)] = nz
        assert torch.equal(sel[b].long(), exp), b
        assert int(cnt[b]) == int(m[b].sum()), b


# --------------------------------------------------------------------------------------------- (b) kernel arguments


def explicit_args(q_lat, lat, slots, sel, pos):
    """decode_kernel_args by plain per-row loops (the definition)."""
    B = q_lat.shape[0]
    S, Cmax, _ = lat.shape
    P4 = Cmax // 4
    Bp = B // 2
    idxT = torch.zeros(128, B * 4, dtype=torch.int32)
    bias = torch.full((128, B * 5), NEG)
    orow = torch.zeros(1, B, dtype=torch.int32)
    for b in range(B):
        s, p = int(slots[b]), int(pos[b])
        for k in range(dsa.TOPK_POOLS):
            j = int(sel[b, k])
            idxT[k % 128, 4 * b + k // 128] = min(max(s * P4 + (j if j >= 0 else 0), 0), S * P4 - 1)
            if j >= 0:
                bias[k % 128, 5 * b + k // 128] = 0.0
        orow[0, b] = min(s * P4 + min((p + 1) // 4, P4 - 1), S * P4 - 1)
        for i in range((p + 1) % 4):
            bias[4 * (b % Bp) + i, 5 * b + 4] = 0.0
    return idxT, orow, bias


def test_kernel_args_match_definition_and_share_the_cache():
    q_lat, lat, slots, pos, m = decode_case(8, 10, 4608, 4096, 11, extra_pos=(0, 3, 1203, 2047, 4095, 2052))
    sel, _ = dsa.compact_pools(m)
    q2, rows, idxT, orow, bias = dsa.decode_kernel_args(q_lat, lat, slots, sel, pos)
    e_idx, e_orow, e_bias = explicit_args(q_lat, lat, slots, sel, pos)
    assert torch.equal(idxT, e_idx) and torch.equal(orow, e_orow) and torch.equal(bias, e_bias)
    assert rows.shape == (10 * 4608 // 4, 2048) and rows.data_ptr() == lat.data_ptr() and rows._base is lat
    assert idxT.dtype == orow.dtype == torch.int32 and bias.dtype == torch.float32 and q2.dtype == torch.bfloat16


def test_adversarial_indices_stay_in_range():
    """Slots 0 and S-1, the last pool of the slot, counts 0 and 512, pos 0 / 3 / Cmax - 1 and a context C < Cmax: every
    id the kernel uses as a DMA offset is in [0, S * Cmax/4), and the kernel runs on them (its DMAs use oob_mode error,
    which the simulator enforces)."""
    S, Cmax, C = 6, 9216, 9216
    P4 = Cmax // 4
    slots = torch.tensor([0, S - 1, S - 1, 0, 2, S - 1, 1, 0], dtype=torch.int32)
    pos = torch.tensor([0, Cmax - 1, 3, Cmax - 1, 2047, 2048, Cmax - 2, 4], dtype=torch.int32)
    m = random_selection(pos, C // 4, 5)
    m[1, -1] = True  # the last pool of the last slot
    m[1, :] = False
    m[1, torch.arange(P4 - 512, P4)] = True  # 512 selected, ending at the last pool
    sel, cnt = dsa.compact_pools(m)
    assert int(cnt[0]) == 0 and int(cnt[1]) == 512 and int(sel[1, -1]) == P4 - 1
    g = torch.Generator().manual_seed(3)
    lat = torch.randn(S, Cmax, dsa.KV_LORA, generator=g).to(torch.bfloat16)
    q_lat = (torch.randn(8, 8, dsa.KV_LORA, generator=g) * 0.06).to(torch.bfloat16)
    args = dsa.decode_kernel_args(q_lat, lat, slots, sel, pos)
    idxT, orow = args[2], args[3]
    for t in (idxT, orow):
        assert int(t.min()) >= 0 and int(t.max()) < S * P4, (int(t.min()), int(t.max()))
    assert int(orow[0, 1]) == (S - 1) * P4 + P4 - 1 and int(idxT[127, 4 * 1 + 3]) == (S - 1) * P4 + P4 - 1
    o = dsa._DECODE_ATTN[dsa.DECODE_PROGS](*args)
    ref = token_set_reference(q_lat, lat, slots, m, pos)
    assert bool(o.float().isfinite().all()) and _rel(o.float(), ref) < 5e-3


# --------------------------------------------------------------------------------------------- (c) kernel alone


@pytest.mark.parametrize("B", [2, 8, 16, 32])
def test_kernel_token_set(B):
    q_lat, lat, slots, pos, m = decode_case(B, 17, 9216, 9216, 100 + B, extra_pos=(0, 1, 2, 3, 2046, 2047, 9215))
    sel, _ = dsa.compact_pools(m)
    o = dsa._DECODE_ATTN[dsa.DECODE_PROGS](*dsa.decode_kernel_args(q_lat, lat, slots, sel, pos))
    ref = token_set_reference(q_lat, lat, slots, m, pos)
    err = _rel(o.float(), ref)
    rows = [_rel(o[b].float(), ref[b]) for b in range(B)]
    _record(dict(kind="kernel_token_set", B=B, rel_err=err, max_row_err=max(rows), ok=err <= 5e-3))
    assert err <= 5e-3 and max(rows) <= 5e-3, (err, rows)


@pytest.mark.parametrize("B", [1, 34])
def test_odd_and_chunked_batches(B):
    """mla_attention_decode pads an odd B with one row (slot 0, pos 0) and splits B > 32 into kernel calls of <= 32."""
    w = {"w_uk": (torch.randn(8, 256, 512) * 0.05).to(torch.bfloat16),
         "w_uv": (torch.randn(8, 256, 512) * 0.05).to(torch.bfloat16)}
    q_lat_unused, lat, slots, pos, m = decode_case(B, 5, 4096, 4096, 200 + B, extra_pos=(2, 3049))
    q = (torch.randn(B, 1, 8, 256) * 0.5).to(torch.bfloat16)
    calls = []
    real = dsa._DECODE_ATTN[dsa.DECODE_PROGS]

    def spy(*args):
        calls.append(args[0].shape[0])
        return real(*args)

    prev = dsa.use_decode_kernel(spy)
    try:
        o = dsa.mla_attention_decode(q, w, lat, slots, m.view(B, 1, -1), pos.view(B, 1))
    finally:
        dsa.use_decode_kernel(prev)
    assert calls == ([2] if B == 1 else [32, 2]), calls
    q_lat = torch.einsum("bhd,hdr->bhr", q.view(B, 8, 256), w["w_uk"]) * dsa.SCALE
    ref = torch.einsum("bhr,hvr->bhv", token_set_reference(q_lat, lat, slots, m, pos), w["w_uv"].float())
    assert o.shape == (B, 1, 8, 256) and _rel(o.view(B, 8, 256).float(), ref) < 1e-2


# --------------------------------------------------------------------------------------------- (d) real weights


@pytest.fixture(scope="module", params=[0, 7])
def shard(request):
    if not Path(MODEL_DIR, "config.json").exists():
        pytest.skip(f"checkpoint not mounted at {MODEL_DIR}")
    from merlin.serving.glm5_flash.reference.weights import Checkpoint

    return request.param, dsa.shard_dsa(Checkpoint(MODEL_DIR), 3, request.param, 8)


def _x(n, seed):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n, dsa.HIDDEN, generator=g)
    return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)


def _positions(B: int, C: int, seed: int):
    """B 1: one long-context row (pool phase (C / 1024) % 4 below C). B >= 8: a fresh slot (pos (C / 1024) % 4: 0, 1 or
    2), the first complete pool (pos 3), the last position of the bucket, < 512 visible pools (pos 1203 / 2046 when
    C > 2048, else 1202 / 1501), rows at every pos % 4 phase at long contexts, and one padded row at the end."""
    g = torch.Generator().manual_seed(seed)
    if B == 1:
        return [C - 1 - (C // 1024) % 4]
    base = [(C // 1024) % 4, 3, C - 1, 1203 if C > 2048 else 1202, 2046 if C > 2048 else 1501]
    pos = base[:B]
    while len(pos) < B:
        p = int(torch.randint(2052 if C > 2052 else 4, C - 4, (1,), generator=g))
        pos.append(p - p % 4 + len(pos) % 4)
    return pos


@pytest.mark.parametrize("B", [1, 8, 16])
@pytest.mark.parametrize("C", [2048, 4096, 8192, 9216])
def test_real_weights_decode(shard, B, C):
    rank, w = shard
    S, Cmax = B + 2, 9216
    g = torch.Generator().manual_seed(B * 100 + C)
    cache = dsa.new_cache(S, Cmax, pooled=True)
    for k in ("lat", "ik", "ig", "pk"):  # stale random contents everywhere (reused slots)
        cache[k] = (torch.randn(cache[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(cache[k].dtype)
    pos = _positions(B, C, B + C)
    nv = [1] * B
    slots = list(range(1, B + 1))
    if B >= 8:  # one padded row (slot 0, n_valid 0, position 0)
        nv[-1], slots[-1], pos[-1] = 0, 0, 0
    ape = w["idx_ape"]
    for s, p in zip(slots, pos):  # the pooled-key cache of every complete pool before the step
        nc = p // dsa.KPOOL
        if nc and s:
            cache["pk"][s, :nc] = dsa.pool_keys(cache["ik"][s:s + 1, :nc * 4], cache["ig"][s:s + 1, :nc * 4], ape)[0]
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    slots_t, start, n_valid = i32(slots), i32(pos), i32(nv)
    x = _x(B, B + C).view(B, 1, dsa.HIDDEN)
    outs = {}
    for attn in ("auto", "dense"):  # round 14: both on the torch front (the NKI front: test_dsa_front_nki.py)
        cc = {k: v.clone() for k, v in cache.items()}
        outs[attn] = dsa.dsa_forward(x, w, cc["lat"], cc["ik"], cc["ig"], slots_t, start, n_valid, C, attn=attn,
                                     debug=True, pk=cc["pk"], front="torch")
        outs[attn]["lat"] = cc["lat"]
    a, d = outs["auto"], outs["dense"]
    assert torch.equal(a["scores"], d["scores"]) and torch.equal(a["poolsel"], d["poolsel"])  # selection unchanged
    assert torch.equal(a["lat"], d["lat"])
    assert bool(a["y"].float().isfinite().all())  # padded rows included
    valid = n_valid > 0
    # the attention itself, on the step's bf16 q and the post-write cache, against fp32 references over the selection
    q = dsa.project(x.view(B, -1), w)[0].view(B, 1, -1, dsa.QK_DIM)
    poolsel = a["poolsel"]
    pos2 = start[:, None]
    o_nki = dsa.mla_attention_decode(q, w, a["lat"], slots_t, poolsel, pos2).float()
    w32 = {k: w[k].float() for k in ("w_uk", "w_uv")}
    lat32 = a["lat"].float()
    o_dense = dsa.mla_attention(q.float(), w32, dsa.read_ctx(lat32, slots_t, C), dsa.token_mask(poolsel, pos2, C))
    o_sparse = dsa.mla_attention_sparse(q.float(), w32, lat32, slots_t, poolsel, pos2, C)
    e_dense = _rel(o_nki[valid], o_dense[valid])
    e_sparse = _rel(o_nki[valid], o_sparse[valid])
    e_y = _rel(a["y"].float()[valid], d["y"].float()[valid])
    nsel = poolsel.view(B, -1).sum(-1).tolist()
    _record(dict(kind="real_weights_decode", rank=rank, B=B, C=C, pos=pos, n_sel=nsel, rel_err_vs_dense_fp32=e_dense,
                 rel_err_vs_sparse_fp32=e_sparse, y_rel_vs_dense_path=e_y, ok=max(e_dense, e_sparse) <= TOL))
    assert e_dense <= TOL and e_sparse <= TOL and e_y <= TOL, (e_dense, e_sparse, e_y)
    assert e_dense <= 6e-3, e_dense  # bf16 operands and one output rounding: far below the tolerance


# --------------------------------------------------------------------------------------------- (e) activation


class _Count:
    def __init__(self, real, name, log):
        self.real, self.name, self.log = real, name, log

    def __getitem__(self, grid):
        def run(*args, **kw):
            self.log.append((self.name, grid, [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)],
                             [a.data_ptr() for a in args if isinstance(a, torch.Tensor)]))
            return self.real[grid](*args, **kw)
        return run


def test_decode_default_runs_the_kernel_and_never_reads_dense_lat(monkeypatch):
    """Activation (CPU): the engine's decode call `dsa_forward(h, w, lat, ik, ig, slots, start, n_valid, Cb, pk=pk)`
    (T == 1, no attn argument, no env flag) runs the round-14 NKI front (which builds the gather list on device) and the
    kernel once each, with the cache itself as lat_rows, and never builds the dense lat[slots][:, :C] (nor reads
    pk[slots] in torch); a prefill call (T > 1) runs neither; front="torch" keeps the round-8 compaction."""
    w = _synthetic_weights()
    B, S, Cmax, C = 8, 10, 4608, 4096
    cache = {k: (torch.randn(v.shape) * 0.5).to(v.dtype) for k, v in dsa.new_cache(S, Cmax, pooled=True).items()}
    log, reads = [], []
    monkeypatch.setattr(dsa, "_DECODE_ATTN", _Count(dsa._DECODE_ATTN, "attn", log))
    monkeypatch.setattr(dsa, "_NONZERO", _Count(dsa._NONZERO, "compact", log))
    b16 = cache["pk"].dtype == torch.bfloat16  # plan 6: the bf16 pooled-key cache runs the bf16 front entry
    monkeypatch.setattr(dsa, "_FRONT", _Count(dsa._FRONT, "front_f32" if b16 else "front", log))
    monkeypatch.setattr(dsa, "_FRONT_B16", _Count(dsa._FRONT_B16, "front" if b16 else "front_b16", log))
    real_read = dsa.read_ctx
    monkeypatch.setattr(dsa, "read_ctx", lambda cache_, slots_, C_: reads.append(tuple(cache_.shape)) or
                        real_read(cache_, slots_, C_))
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    slots, start, nv = i32(list(range(1, 8)) + [0]), i32([4000, 3, 2051, 1203, 100, 4095, 2999, 0]), i32([1] * 7 + [0])
    x = torch.randn(B, 1, dsa.HIDDEN).to(torch.bfloat16)
    y = dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], slots, start, nv, C, pk=cache["pk"])
    assert y.shape == (B, 1, dsa.HIDDEN) and bool(y.float().isfinite().all())
    assert [(n, g) for n, g, _, _ in log] == [("front", 2), ("attn", 2)], log
    assert log[1][3][1] == cache["lat"].data_ptr() and log[1][2][1] == (S * Cmax // 4, 2048)  # the cache, no copy
    assert log[0][3][2] == cache["pk"].data_ptr() and log[0][2][2] == (S, Cmax // 4 * dsa.IDX_DIM)  # pk itself
    assert reads == [], reads  # the kernel reads pk; no torch read_ctx at decode, no dense lat read
    log.clear(), reads.clear()
    dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], slots, start, nv, C, pk=cache["pk"], front="torch")
    assert [(n, g) for n, g, _, _ in log] == [("compact", 2), ("attn", 2)], log  # round 8's torch front
    assert reads == [(S, Cmax // 4, dsa.IDX_DIM)], reads  # only the pooled-key cache; no dense lat read
    log.clear(), reads.clear()
    T = 64
    xp = torch.randn(1, T, dsa.HIDDEN).to(torch.bfloat16)
    dsa.dsa_forward(xp, w, cache["lat"], cache["ik"], cache["ig"], i32([2]), i32([128]), i32([T]), 256, pk=cache["pk"])
    assert log == [] and (S, Cmax, dsa.KV_LORA) in reads  # prefill: the dense path, unchanged
    log.clear(), reads.clear()
    dsa.dsa_forward(x, w, cache["lat"], cache["ik"], cache["ig"], slots, start, nv, C, attn="dense", pk=cache["pk"])
    assert log == [] and (S, Cmax, dsa.KV_LORA) in reads  # the control
    with pytest.raises(ValueError):
        dsa.dsa_forward(xp, w, cache["lat"], cache["ik"], cache["ig"], i32([2]), i32([128]), i32([T]), 256,
                        attn="nki", pk=cache["pk"])


def _synthetic_weights():
    from merlin.serving.glm5_flash.neuron.ops.common import Fp8W

    g = torch.Generator().manual_seed(9)

    def fp8(o, i):
        return Fp8W((torch.randn(o, i, generator=g) * 0.5).to(torch.float8_e4m3fn),
                    torch.full((o // 128, i // 128), 0.02))

    bf = lambda *s: (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)  # noqa: E731
    return {"q_a": fp8(dsa.Q_LORA, dsa.HIDDEN), "q_a_norm": torch.ones(dsa.Q_LORA, dtype=torch.bfloat16),
            "q_b": fp8(8 * dsa.QK_DIM, dsa.Q_LORA), "kv_a": fp8(dsa.KV_LORA, dsa.HIDDEN),
            "kv_a_norm": torch.ones(dsa.KV_LORA, dtype=torch.bfloat16), "w_uk": bf(8, 256, 512), "w_uv": bf(8, 256, 512),
            "o": fp8(dsa.HIDDEN, 8 * dsa.V_DIM), "idx_wq": bf(4096, dsa.Q_LORA), "idx_kg": bf(256, dsa.HIDDEN),
            "idx_wp": bf(32, dsa.HIDDEN), "idx_kn_w": torch.ones(128, dtype=torch.bfloat16),
            "idx_kn_b": torch.zeros(128, dtype=torch.bfloat16), "idx_ape": torch.randn(4, 128, generator=g)}


# --------------------------------------------------------------------------------------------- (f) compile + BIRSim

_COMPILE = r"""
import glob, json, os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from merlin.serving.glm5_flash.neuron.ops import dsa
from merlin.serving.glm5_flash.neuron.ops.dsa_decode_nki import dsa_decode_tkg
from merlin.serving.glm5_flash.neuron.tests.test_dsa_decode_nki import decode_case, token_set_reference
B, P4, which = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
Cmax = 4 * P4
q_lat, lat, slots, pos, m = decode_case(B, 17, Cmax, Cmax, 7 * B + P4, extra_pos=(0, 3, 2046, Cmax - 1))
art = tempfile.mkdtemp(prefix=f"dsa_{which}_B{B}_P{P4}_")
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
if which == "kernel":
    sel = torch.zeros(B, 512, dtype=torch.int32) - 1
    for b in range(B):
        nz = torch.nonzero(m[b]).flatten()
        sel[b, :len(nz)] = nz.to(torch.int32)
    q2, rows, idxT, orow, bias = dsa.decode_kernel_args(q_lat, lat, slots, sel, pos)
    ins = {"q_lat": bf(q2), "lat_rows": bf(rows), "idxT": idxT.numpy(), "orow": orow.numpy(), "bias": bias.numpy()}
    func, sim = dsa_decode_tkg, True
else:  # the compaction, called as dsa.compact_pools calls it (BIRSim aborts on nkilib's own staging-tile reads)
    src = ("from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices as F\n"
           f"def compact(input_tensor, col_start_id):\n    return F.func(input_tensor, col_start_id, n_cols={B}, "
           f"chunk_size={P4})\n")
    open(os.path.join(art, "compact_wrap.py"), "w").write(src)
    sys.path.insert(0, art)
    import compact_wrap
    ins = {"input_tensor": m.t().float().contiguous().numpy(), "col_start_id": np.zeros((1,), np.int32)}
    func, sim = compact_wrap.compact, False
k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=sim)
opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
               neuronx_cc_backend_opts=("--enable-perf-sim",))
nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                            enable_cache=False)
compiled = _compile_bir_to_neff(nir, opts, ins)  # neuronx-cc (+ BIRSim at the end of compilation); nothing executes
assert os.path.getsize(opts.output_path) > 0
err = None
if sim:
    bo = compiled.birsim_outputs[0]
    o = torch.from_numpy(np.frombuffer(bo.tobytes(), dtype=ml_dtypes.bfloat16).astype(np.float32).reshape(bo.shape))
    ref = token_set_reference(q_lat, lat, slots, m, pos)
    err = float((o - ref).norm() / ref.norm())
spans, engines = {}, {}
for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc0*_sg00.sg0000.Block1.json"))):
    ev = json.load(open(f))["engine_events"]
    t0 = min(e["start_ts"] for v in ev.values() for e in v)
    t1 = max(e["start_ts"] + e["duration_ns"] for v in ev.values() for e in v)
    core = os.path.basename(f).split(".")[1].split("_")[0]
    spans[core] = round((t1 - t0) / 1e3, 2)
    engines[core] = {n: dict(n=len(l), busy_us=round(sum(e["duration_ns"] for e in l) / 1e3, 2)) for n, l in ev.items()}
print("RESULT", json.dumps(dict(which=which, B=B, P=P4, rel_err=err, neff_bytes=os.path.getsize(opts.output_path),
                                perf_sim_span_us=spans, engines=engines)))
"""


def _compile(B, P4, which, tmp_path):
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    return subprocess.Popen([sys.executable, "-c", _COMPILE, str(ROOT), str(B), str(P4), which], env=env, cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _result(proc):
    out, err = proc.communicate(timeout=1500)
    res = [ln for ln in out.splitlines() if ln.startswith("RESULT")]
    assert proc.returncode == 0 and res, out[-3000:] + err[-3000:]
    return json.loads(res[0][len("RESULT "):])


@pytest.mark.parametrize("B,P4", [(8, 512), (8, 2304), (16, 512), (16, 2304)])
def test_neff_compile_and_birsim(B, P4, tmp_path):
    """The kernel compiled by neuronx-cc and run by BIRSim against the fp32 token-set reference (and the compaction
    compiled to a NEFF), in parallel; the perf-sim per-call span of both is recorded (the B 8 kernel must stay well
    below the plan's ~0.3 ms)."""
    pytest.importorskip("neuronxcc")
    procs = {w: _compile(B, P4, w, tmp_path) for w in ("kernel", "compact")}
    res = {w: _result(p) for w, p in procs.items()}
    k, c = res["kernel"], res["compact"]
    span = max(k["perf_sim_span_us"].values())
    _record(dict(kind="neff_birsim", B=B, P=P4, rel_err=k["rel_err"], neff_bytes=k["neff_bytes"],
                 kernel_perf_sim_span_us=span, compact_perf_sim_span_us=max(c["perf_sim_span_us"].values()),
                 kernel_engines=k["engines"].get("nc00"), compact_neff_bytes=c["neff_bytes"],
                 ok=k["rel_err"] <= 5e-3 and span <= 300.0))
    assert k["rel_err"] <= 5e-3, k["rel_err"]
    assert span <= (300.0 if B == 8 else 600.0), span


# --------------------------------------------------------------------------------------------- (g) DMA rule

HBM = ("shared_hbm", "hbm", "private_hbm")


def _buf(t) -> str:
    return str(getattr(t, "buffer", "")).split(".")[-1].split(":")[0].strip("'> ")


def _dynamic(t) -> bool:
    return getattr(t, "_scalar_offset", None) is not None or getattr(t, "_vector_offset", None) is not None


@pytest.mark.parametrize("B", [8, 16])
def test_runtime_offset_dmas_follow_the_device_proven_forms(B):
    import nki.isa as nisa

    from merlin.serving.glm5_flash.neuron.ops import dsa_decode_nki as K

    S, Cmax = 17, 9216
    q_lat, lat, slots, pos, m = decode_case(B, S, Cmax, Cmax, 300 + B, extra_pos=(1, 3, 1203, 9215))
    sel, _ = dsa.compact_pools(m)
    dmas, bad, transposes = [], [], []
    real = {"dma_copy": K.nisa.dma_copy, "dma_transpose": K.nisa.dma_transpose}
    names = ("tensor_copy", "tensor_tensor", "tensor_scalar", "activation", "nc_matmul", "memset", "nc_transpose",
             "tensor_reduce", "reciprocal")
    for nm in names:
        real[nm] = getattr(K.nisa, nm)

    def spy_dma(dst, src, *a, **kw):
        dmas.append(dict(dst=dst, src=src, dge=kw.get("dge_mode"), engine=kw.get("engine"), oob=kw.get("oob_mode"),
                         so=getattr(src, "_scalar_offset", None), vo=getattr(src, "_vector_offset", None)))
        return real["dma_copy"](dst, src, *a, **kw)

    def make_spy(name):
        def spy(*a, **kw):
            if any(_dynamic(v) for v in list(a) + list(kw.values())):
                bad.append(name)
            return real[name](*a, **kw)
        return spy

    try:
        nisa.dma_copy = spy_dma
        nisa.dma_transpose = lambda *a, **kw: transposes.append(1) or real["dma_transpose"](*a, **kw)
        for nm in names:
            setattr(nisa, nm, make_spy(nm))
        o = dsa._DECODE_ATTN[dsa.DECODE_PROGS](*dsa.decode_kernel_args(q_lat, lat, slots, sel, pos))
    finally:
        for nm, fn in real.items():
            setattr(nisa, nm, fn)
    ref = token_set_reference(q_lat, lat, slots, m, pos)
    assert _rel(o.float(), ref) < 5e-3 and not bad and not transposes, (bad, transposes)
    dyn = [d for d in dmas if _dynamic(d["src"]) or _dynamic(d["dst"])]
    Bp = B // 2
    gathers = [d for d in dyn if d["vo"] is not None]
    reads = [d for d in dyn if d["so"] is not None]
    assert len(gathers) == 2 * Bp * 4 and len(reads) == 2 * Bp and len(dyn) == len(gathers) + len(reads)
    NR = S * Cmax // 4
    for d in dyn:
        src, dst = d["src"], d["dst"]
        assert not _dynamic(dst) and _buf(dst) == "sbuf", "runtime offsets only on the HBM source (gathers)"
        assert _buf(src) in HBM and tuple(src._storage_shape) == (NR, 2048), (_buf(src), src._storage_shape)
        assert src._indirect_dim == 0 and src._indirect_stride == 2048, (src._indirect_dim, src._indirect_stride)
        pat = [list(p) for p in src.get_pattern()]
        assert len(pat) == 2 and pat[0][0] != 0 and pat[1][0] == 1, pat
        assert d["oob"] is None  # the default: oob_mode error
        off = d["vo"] if d["vo"] is not None else d["so"]
        assert _buf(off) == "sbuf" and "int32" in str(off.dtype), off
        if d["vo"] is not None:  # partition p reads the row its own offset names: [row step, 128], [1, row]
            assert pat == [[2048, 128], [1, 2048]] and tuple(off.shape) == (128, 1)
            last = src.offset + (pat[1][1] - 1) * pat[1][0]
            assert d["dge"] is None  # moe_cte's default form (HWDGE cannot take a vector offset)
        else:  # every partition inside the one row the scalar offset names
            assert pat == [[512, 4], [1, 512]] and tuple(off.shape) == (1, 1)
            last = src.offset + (pat[0][1] - 1) * pat[0][0] + (pat[1][1] - 1) * pat[1][0]
            assert d["dge"] == nisa.dge_mode.hwdge and d["engine"] in (nisa.engine.sync, nisa.engine.scalar)
        assert 0 <= src.offset and last < 2048, (src.offset, pat)  # inside one 4 KiB row
    _record(dict(kind="dma_rule_trace", B=B, gathers=len(gathers), open_pool_reads=len(reads), ok=True))


# --------------------------------------------------------------------------------------------- (h) plan 9 arms


def _arm(name):
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from merlin.serving.glm5_flash.neuron.ops import dsa_decode_nki as K

    return wrap_nki(nki.jit(getattr(K, name)))


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("B", [2, 8, 16, 32])
def test_pv_flip_arms_bitwise_control(B):
    """Plan 9: the flipped P x lat (K1, the production entry; K2 with softmax groups of 4 rows) equals the round-8
    loop (K0) bit for bit on o_lat: same K = 128 block contractions accumulated in the same block order, the same
    fp32 denominators and normalisation, one bf16 rounding, exact transposes back. Rows at every (pos + 1) % 4 phase,
    rows with < 512 selected pools (pos 0-3, 1203, 2046), slot reuse."""
    q_lat, lat, slots, pos, m = decode_case(B, 17, 9216, 9216, 900 + B, extra_pos=(0, 1, 2, 3, 1203, 2046, 9215, 9214))
    sel, _ = dsa.compact_pools(m)
    args = dsa.decode_kernel_args(q_lat, lat, slots, sel, pos)
    o = {a: _arm(f"dsa_decode_tkg_{a}")[dsa.DECODE_PROGS](*args) for a in ("k0", "k1", "k2")}
    prod = dsa._DECODE_ATTN[dsa.DECODE_PROGS](*args)
    ref = token_set_reference(q_lat, lat, slots, m, pos)
    diff = {a: int((_bits(o[a]) != _bits(o["k0"])).sum()) for a in ("k1", "k2")}
    maxd = {a: float((o[a].float() - o["k0"].float()).abs().max()) for a in ("k1", "k2")}
    _record(dict(kind="pv_flip_bitwise", B=B, differing_elems=diff, max_abs_diff=maxd,
                 rel_err_k0=_rel(o["k0"].float(), ref), rel_err_k1=_rel(o["k1"].float(), ref),
                 ok=not any(diff.values())))
    assert torch.equal(_bits(prod), _bits(o["k1"]))
    assert _rel(o["k1"].float(), ref) <= 5e-3 and _rel(o["k2"].float(), ref) <= 5e-3
    assert diff == {"k1": 0, "k2": 0}, (diff, maxd)


@pytest.mark.parametrize("B", [8, 16])
def test_pv_flip_w_uv_in_kernel(B):
    """Plan 9 arm K3: W_uv applied in the kernel from o^T equals K0's o_lat followed by the bf16 einsum (fp32
    accumulation, one rounding) within bf16 ulps."""
    q_lat, lat, slots, pos, m = decode_case(B, 17, 9216, 9216, 950 + B, extra_pos=(1, 3, 1203, 9215))
    sel, _ = dsa.compact_pools(m)
    args = dsa.decode_kernel_args(q_lat, lat, slots, sel, pos)
    w_uv = (torch.randn(8, dsa.V_DIM, dsa.KV_LORA, generator=torch.Generator().manual_seed(B)) * 0.05).to(
        torch.bfloat16)
    o0 = _arm("dsa_decode_tkg_k0")[dsa.DECODE_PROGS](*args)
    y3 = _arm("dsa_decode_tkg_k3")[dsa.DECODE_PROGS](*args, w_uv.transpose(1, 2).contiguous())
    yref = torch.einsum("bhr,hvr->bhv", o0.float(), w_uv.float())
    y0 = yref.to(torch.bfloat16)
    nd = int((_bits(y3) != _bits(y0)).sum())
    err = _rel(y3.float(), yref)
    _record(dict(kind="pv_flip_w_uv", B=B, differing_elems=nd, of=y0.numel(), rel_err_vs_fp32=err,
                 rel_err_einsum_bf16=_rel(y0.float(), yref), ok=err <= 4e-3))
    assert y3.shape == (B, 8, dsa.V_DIM) and err <= 4e-3, err


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))
