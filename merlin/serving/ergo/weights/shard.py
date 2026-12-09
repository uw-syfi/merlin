"""Per-rank weight shards for a `LayoutConfig` (docs/INTERFACES.md "Weights format" > "Per-rank shards").

Offline (`tools/preshard.py`, deterministic) writes what needs a permute / transpose or is a BF16 TP slice into a
shared, content-named pool `/scratch/models/ergo/shard-pool/` (layouts reuse each other's files and page cache):
    common.safetensors          replicated fp32 norms / residual gates, router [H, E] bf16 + bias, final norm
    attn-tpT-of-N.safetensors   attention TP shard T of N (attn_ref.shard_weights: ROPE_PERM, input-major)
    dense-rI-of-N.safetensors   shared expert + dense layer 0, TP slice I of N
    lm-rI-of-N.safetensors      lm_head vocab shard I of N (input-major)
and per layout only `shards-<layout>/shards.json` (layout + per-rank entries: name, file, byte offset, nbytes,
dtype, shape, part[, strided slice]). Routed experts are NOT copied: whole experts are a row slice of `fp8-row-kn`
and expert-TP (moe_tp > 1) slices are strided reads of the same files (mmap; the TP group shares the pages).

Rank-local tensor names (what the ops consume; shapes for attn_tp 8 / moe_ep 64 / dense_tp 64 / lm_tp 64):
    L{i}.attn.wqkv [8192, (tq+2)*128] bf16 · L{i}.attn.wo [tq*128, 8192] bf16 · L{i}.attn.{q,k}_norm [128] f32
    L{i}.norm.{attn,post_attn,ffn,post_ffn} [8192] f32 · L{i}.gate.{attn,ffn} [8192] f32 (residual-gate logits)
    L{i}.moe.{up [E_L, 8192, 4096], down [E_L, 4096, 8192]} fp8 · L{i}.moe.{up_scale [E_L, 4096], down_scale
    [E_L, 8192]} f32 · L{i}.moe.expert_norm [E_L, 8192] f32 · L{i}.moe.router [8192, 256] bf16 ·
    L{i}.moe.router_bias [256] f32 · L{i}.shared.{up [8192, 8192/dtp], down [8192/dtp, 8192]} bf16 ·
    L{i}.shared.norm [8192] f32 · L0.dense.{up [8192, 32768/dtp], down [32768/dtp, 8192]} bf16 ·
    head.norm [8192] f32 · head.lm [8192, 262144/lm_tp] bf16 (input-major; vocab rows [r*V/n, (r+1)*V/n))
Embedding: host DRAM (`HostEmbedding`, F32 rows gathered per step from `globals.safetensors` of fp8-row-kn).
"""

from __future__ import annotations

import json
import os
import struct
import threading
import time
from dataclasses import dataclass
from queue import Queue

DTYPE_BYTES = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1, "I32": 4, "I64": 8, "F16": 2}
H, NQ, NKV, D, E, I_MOE, I_SH, I_DENSE, V = 8192, 64, 8, 128, 256, 4096, 8192, 32768, 262144
N_LAYERS = 64


def torch_dtype(name: str):
    import torch

    return {"F32": torch.float32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8,
            "I32": torch.int32, "I64": torch.int64, "F16": torch.float16}[name]


def st_dtype(t) -> str:
    import torch

    return {torch.float32: "F32", torch.bfloat16: "BF16", torch.float8_e4m3fn: "F8_E4M3", torch.uint8: "U8",
            torch.int32: "I32", torch.int64: "I64", torch.float16: "F16"}[t.dtype]


def read_header(path: str) -> tuple[int, dict]:
    """-> (absolute byte offset of the data section, header dict)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


@dataclass
class Entry:
    name: str  # rank-local name
    file: str  # path relative to the shard dir ("../fp8-row-kn/..." for experts)
    offset: int  # absolute byte offset in the file
    nbytes: int
    dtype: str  # safetensors dtype
    shape: list[int]
    part: str  # accounting bucket: experts | attn | shared | dense | router | norms | head
    sl: list | None = None  # [dim, start, stop]: a strided slice of the region (expert-TP); None = whole region

    def to_json(self) -> list:
        v = [self.name, self.file, self.offset, self.nbytes, self.dtype, self.shape, self.part]
        return v + [self.sl] if self.sl else v

    @classmethod
    def from_json(cls, v: list) -> "Entry":
        return cls(*v)

    @property
    def out_shape(self) -> list[int]:
        if not self.sl:
            return list(self.shape)
        d, a, b = self.sl
        sh = list(self.shape)
        sh[d] = b - a
        return sh

    @property
    def out_bytes(self) -> int:
        n = DTYPE_BYTES[self.dtype]
        for x in self.out_shape:
            n *= x
        return n


def tensor_entry(path: str, rel: str, tname: str, name: str, part: str, rows: tuple[int, int] | None = None,
                 _cache: dict = {}) -> Entry:  # noqa: B006 - header cache
    """Entry for tensor `tname` of safetensors file `path` (optionally rows [a, b) of its leading dim)."""
    if path not in _cache:
        _cache[path] = read_header(path)
    base, hdr = _cache[path]
    m = hdr[tname]
    shape = list(m["shape"])
    nb = DTYPE_BYTES[m["dtype"]]
    for s in shape:
        nb *= s
    off = base + m["data_offsets"][0]
    if rows is not None:
        a, b = rows
        row = nb // shape[0]
        off += a * row
        nb = (b - a) * row
        shape = [b - a] + shape[1:]
    return Entry(name, rel, off, nb, m["dtype"], shape, part)


# ------------------------------------------------------------------------------------------------ plan / preshard


def is_global(i: int) -> bool:
    return (i + 1) % 4 == 0


def attn_file(tp_idx: int, tp: int) -> str:
    return f"attn-tp{tp_idx}-of-{tp}.safetensors"


def dense_file(idx: int, tp: int) -> str:
    return f"dense-r{idx}-of-{tp}.safetensors"


def lm_file(idx: int, tp: int) -> str:
    return f"lm-r{idx}-of-{tp}.safetensors"


def build_common(src) -> dict:
    """Replicated small tensors (fp32 norms / gates, router bf16 + bias)."""
    out = {}
    for i in range(N_LAYERS):
        p = f"layers.{i}."
        out[f"L{i}.norm.attn"] = src.get(p + "attention_norm.weight")
        out[f"L{i}.norm.post_attn"] = src.get(p + "post_attention_norm.weight")
        out[f"L{i}.norm.ffn"] = src.get(p + "ffn_norm.weight")
        out[f"L{i}.norm.post_ffn"] = src.get(p + "post_ffn_norm.weight")
        out[f"L{i}.gate.attn"] = src.get(p + "post_attention_residual.scale")
        out[f"L{i}.gate.ffn"] = src.get(p + "post_ffn_residual.scale")
        if i >= 1:
            out[f"L{i}.moe.router"] = src.get(p + "feed_forward.gate_kernel")
            out[f"L{i}.moe.router_bias"] = src.get(p + "feed_forward.router_bias")
            out[f"L{i}.shared.norm"] = src.get(p + "feed_forward.shared_expert_output_norm.scale")
    out["head.norm"] = src.get("norm.weight")
    return {k: v.contiguous() for k, v in out.items()}


def build_attn(src, tp_idx: int, tp: int) -> dict:
    from merlin.serving.ergo.neuron.ops.attn_ref import shard_weights

    out = {}
    for i in range(N_LAYERS):
        p = f"layers.{i}.attention."
        rw = shard_weights(src.get(p + "wqkv.weight"), src.get(p + "wo.weight"), src.get(p + "q_norm.weight"),
                           src.get(p + "k_norm.weight"), tp, tp_idx)
        out[f"L{i}.attn.wqkv"], out[f"L{i}.attn.wo"] = rw.W_qkv, rw.W_out
        out[f"L{i}.attn.q_norm"], out[f"L{i}.attn.k_norm"] = rw.q_norm, rw.k_norm
    return out


def _sl(n: int, tp: int, idx: int) -> slice:
    k = n // tp
    return slice(idx * k, (idx + 1) * k)


def build_dense(src, idxs: list[int], tp: int) -> dict[int, dict]:
    """Shared expert (layers 1-63) + dense layer 0, TP over the intermediate dim, input-major."""
    out = {r: {} for r in idxs}
    for i in range(1, N_LAYERS):
        p = f"layers.{i}.feed_forward."
        up, down = src.get(p + "shared_up_proj"), src.get(p + "shared_down_proj")  # (in, out) both
        for r in idxs:
            s = _sl(I_SH, tp, r)
            out[r][f"L{i}.shared.up"] = up[:, s].contiguous()
            out[r][f"L{i}.shared.down"] = down[s, :].contiguous()
    up, down = src.get("layers.0.feed_forward.up.weight"), src.get("layers.0.feed_forward.down.weight")  # [out, in]
    for r in idxs:
        s = _sl(I_DENSE, tp, r)
        out[r]["L0.dense.up"] = up[s, :].t().contiguous()
        out[r]["L0.dense.down"] = down[:, s].t().contiguous()
    return out


def build_lm(src, idxs: list[int], tp: int) -> dict[int, dict]:
    lm = src.get("output.weight")  # [V, H]
    return {r: {"head.lm": lm[_sl(V, tp, r), :].t().contiguous()} for r in idxs}


def pool_files(layout) -> list[tuple[str, str, object]]:
    """(kind, file name, arg) of every pool file a layout needs."""
    out = [("common", "common.safetensors", None)]
    out += [("attn", attn_file(t, layout.attn_tp), t) for t in range(layout.attn_tp)]
    out += [("dense", dense_file(i, layout.dense_tp), i) for i in range(layout.dense_tp)]
    out += [("lm", lm_file(i, layout.lm_tp), i) for i in range(layout.lm_tp)]
    return out


def rank_entries(layout, rank: int, shard_dir: str, fp8_dir: str, pool_dir: str) -> list[Entry]:
    """Every tensor rank `rank` loads, in load order (layer by layer). Paths are relative to `shard_dir`.
    Experts come straight from `fp8_dir`: whole experts are a row slice (contiguous); with moe_tp > 1 the
    intermediate slice is a strided `sl` (up [E, H, I] -> columns, up_scale [E, I] -> columns, down [E, I, H] -> rows;
    down_scale and the expert norm stay whole)."""
    rel_fp8 = os.path.relpath(fp8_dir, shard_dir)
    rel_pool = os.path.relpath(pool_dir, shard_dir)
    tp = layout.attn_tp
    _, _, tpi = layout.attn_coords(rank)
    ep, mtp = layout.moe_coords(rank)
    el = E // layout.moe_ep
    erows = (ep * el, (ep + 1) * el)
    il = I_MOE // layout.moe_tp
    isl = (mtp * il, (mtp + 1) * il)
    out: list[Entry] = []

    def add(fn, names, part):
        for n in names:
            out.append(tensor_entry(os.path.join(pool_dir, fn), f"{rel_pool}/{fn}", n, n, part))

    cf, af = "common.safetensors", attn_file(tpi, tp)
    df, lf = dense_file(rank % layout.dense_tp, layout.dense_tp), lm_file(rank % layout.lm_tp, layout.lm_tp)
    for i in range(N_LAYERS):
        add(cf, [f"L{i}.norm.{k}" for k in ("attn", "post_attn", "ffn", "post_ffn")]
            + [f"L{i}.gate.attn", f"L{i}.gate.ffn"], "norms")
        add(af, [f"L{i}.attn.{k}" for k in ("wqkv", "wo", "q_norm", "k_norm")], "attn")
        if i == 0:
            add(df, ["L0.dense.up", "L0.dense.down"], "dense")
            continue
        add(cf, [f"L{i}.moe.router", f"L{i}.moe.router_bias"], "router")
        add(cf, [f"L{i}.shared.norm"], "norms")
        add(df, [f"L{i}.shared.up", f"L{i}.shared.down"], "shared")
        for proj, short in (("up_proj", "up"), ("down_proj", "down")):
            fn = f"experts-{i:03d}-{short}.safetensors"
            path = os.path.join(fp8_dir, fn)
            base = f"layers.{i}.feed_forward.{proj}"
            w = tensor_entry(path, f"{rel_fp8}/{fn}", base + "_fp8", f"L{i}.moe.{short}", "experts", erows)
            sc = tensor_entry(path, f"{rel_fp8}/{fn}", base + "_fp8_scale", f"L{i}.moe.{short}_scale", "experts",
                              erows)
            if layout.moe_tp > 1:
                w.sl = [2, *isl] if short == "up" else [1, *isl]
                if short == "up":
                    sc.sl = [1, *isl]
            out += [w, sc]
        fn = f"layer-{i:03d}.safetensors"
        out.append(tensor_entry(os.path.join(fp8_dir, fn), f"{rel_fp8}/{fn}",
                                f"layers.{i}.feed_forward.expert_output_norm.scale", f"L{i}.moe.expert_norm", "experts",
                                erows))
    add(cf, ["head.norm"], "norms")
    add(lf, ["head.lm"], "head")
    return out


def hbm_by_part(entries: list[Entry]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in entries:
        out[e.part] = out.get(e.part, 0) + e.out_bytes
    out["total"] = sum(v for k, v in out.items())
    return out


# ------------------------------------------------------------------------------------------------ load


class ShardSet:
    """Reads `shards.json` of a pre-shard directory."""

    def __init__(self, shard_dir: str):
        self.dir = shard_dir
        self.meta = json.load(open(os.path.join(shard_dir, "shards.json")))
        self.layout = self.meta["layout"]

    def entries(self, rank: int) -> list[Entry]:
        return [Entry.from_json(v) for v in self.meta["ranks"][str(rank)]["entries"]]

    def path(self, e: Entry) -> str:
        return os.path.normpath(os.path.join(self.dir, e.file))


@dataclass
class LoadStats:
    bytes: int = 0
    tensors: int = 0
    read_s: float = 0.0  # summed reader-thread time
    h2d_s: float = 0.0  # summed main-thread transfer time (incl. sync at the end)
    wall_s: float = 0.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["gbps_wall"] = self.bytes / max(self.wall_s, 1e-9) / 1e9
        d["gbps_read"] = self.bytes / max(self.read_s, 1e-9) / 1e9
        d["gbps_h2d"] = self.bytes / max(self.h2d_s, 1e-9) / 1e9
        return d


def _read_into(fd: int, buf, offset: int, nbytes: int, chunk: int = 1 << 26) -> None:
    mv = memoryview(buf)
    done = 0
    while done < nbytes:
        n = os.preadv(fd, [mv[done:min(nbytes, done + chunk)]], offset + done)
        if n <= 0:
            raise IOError(f"short read at {offset + done}")
        done += n


def _read_strided(path: str, e: Entry):
    import numpy as np

    return _fill(path, e, np.empty(e.out_bytes, dtype=np.uint8))


def _fill(path: str, e: Entry, buf):
    """Copy entry `e` (region, or its strided slice) from the file's mmap (page cache, file THPs) into numpy uint8
    `buf` (len >= e.out_bytes); returns the torch tensor view of it. mmap + copyto into a reused buffer measured
    7.7 GB/s per thread vs 4.6 (preadv, reused) and 1.8 (preadv into a fresh allocation)."""
    import numpy as np
    import torch

    isz = DTYPE_BYTES[e.dtype]
    shape = list(e.shape[:-1]) + [e.shape[-1] * isz]
    arr = np.memmap(path, dtype=np.uint8, mode="r", offset=e.offset, shape=tuple(shape))
    n = e.out_bytes
    if e.sl:
        d, a0, b0 = e.sl
        if d == len(shape) - 1:
            a0, b0 = a0 * isz, b0 * isz
        idx = [slice(None)] * len(shape)
        idx[d] = slice(a0, b0)
        src = arr[tuple(idx)]
        np.copyto(buf[:n].reshape(src.shape), src)
    else:
        np.copyto(buf[:n].reshape(arr.shape), arr)
    del arr
    return torch.from_numpy(buf[:n]).view(torch_dtype(e.dtype)).reshape(e.out_shape)


def load_rank(shard_dir: str, rank: int, device=None, names=None, prepare=None, readers: int = 4,
              queue_depth: int = 6, stats: LoadStats | None = None, reuse_buffers: bool = True) -> dict:
    """Load rank `rank`'s tensors: reader threads copy each entry from the file's mmap into a CPU buffer, the calling
    thread moves it to `device` (None = keep on CPU, "discard" = read only). With a device and no `prepare`, the
    readers reuse a pool of queue_depth + readers buffers (returned once `.to(device)` has returned, which is a
    blocking copy), so host memory stays at a few tensors and no fresh pages are faulted per tensor.
    `names`: optional predicate on the rank-local name. `prepare(layer, {name: cpu tensor}) -> {name: tensor}` runs on
    CPU per layer group (e.g. a kernel's blocked layout) before the transfer. Returns {name: tensor}."""
    import numpy as np

    ss = ShardSet(shard_dir)
    ents = [e for e in ss.entries(rank) if names is None or names(e.name)]
    st = stats or LoadStats()
    t_start = time.perf_counter()
    pooled = reuse_buffers and device is not None and prepare is None and bool(ents)
    free: Queue = Queue()
    if pooled:
        mx = max(e.out_bytes for e in ents)
        for _ in range(queue_depth + readers):
            free.put(np.empty(mx, dtype=np.uint8))
    lock = threading.Lock()
    nxt = [0]
    consumed = [0]
    results: dict[int, tuple] = {}
    cv = threading.Condition()
    failed: list = []  # reader exception: fail fast instead of waiting forever on its entry

    def reader():
        try:
            while True:
                with lock:
                    if nxt[0] >= len(ents) or failed:
                        return
                    k = nxt[0]
                    nxt[0] += 1
                e = ents[k]
                with cv:  # keep at most queue_depth tensors ahead of the consumer
                    cv.wait_for(lambda: k - consumed[0] < queue_depth or bool(failed))
                    if failed:
                        return
                buf = free.get() if pooled else np.empty(e.out_bytes, dtype=np.uint8)
                t0 = time.perf_counter()
                t = _fill(ss.path(e), e, buf)
                dt = time.perf_counter() - t0
                with cv:
                    results[k] = (t, buf)
                    st.read_s += dt
                    cv.notify_all()
        except BaseException as ex:  # noqa: BLE001  (e.g. missing/short pool file: re-raised by consumer)
            with cv:
                failed.append((ents[k].name if "k" in locals() else "?", ex))
                cv.notify_all()

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(readers)]
    for th in threads:
        th.start()
    out: dict = {}
    group: dict = {}
    group_layer = None

    def put(n, t):
        if device == "discard":  # host-side read benchmark
            return
        out[n] = t.to(device) if device is not None else t

    def flush(layer, grp):
        if prepare is not None and layer is not None:
            grp = prepare(layer, grp)
        t0 = time.perf_counter()
        for n, t in grp.items():
            put(n, t)
        st.h2d_s += time.perf_counter() - t0

    for k in range(len(ents)):
        with cv:
            cv.wait_for(lambda: k in results or bool(failed))
            if failed and k not in results:
                name, ex = failed[0]
                raise RuntimeError(f"load_rank({shard_dir!r}, rank {rank}): reading {name} failed: "
                                   f"{type(ex).__name__}: {ex}") from ex
            t, buf = results.pop(k)
            consumed[0] = k + 1
            cv.notify_all()
        e = ents[k]
        st.bytes += e.out_bytes
        st.tensors += 1
        if pooled:
            t0 = time.perf_counter()
            put(e.name, t)
            st.h2d_s += time.perf_counter() - t0
            free.put(buf)
            continue
        layer = int(e.name[1:e.name.index(".")]) if e.name.startswith("L") else None
        if layer != group_layer and group:
            flush(group_layer, group)
            group = {}
        group_layer = layer
        group[e.name] = t
    if group:
        flush(group_layer, group)
    for th in threads:
        th.join()
    if device not in (None, "discard") and out:
        t0 = time.perf_counter()
        next(reversed(out.values())).reshape(-1)[:1].cpu()  # transfers are ordered: the last one done = all done
        st.h2d_s += time.perf_counter() - t0
    st.wall_s += time.perf_counter() - t_start
    return out


class HostEmbedding:
    """The F32 embedding table in host DRAM (mmap of fp8-row-kn/globals.safetensors; the page cache shares it between
    the rank processes). `gather(ids) -> [T, 8192] fp32` (copy)."""

    def __init__(self, fp8_dir: str, name: str = "tok_embeddings.weight"):
        import numpy as np

        path = os.path.join(fp8_dir, "globals.safetensors")
        e = tensor_entry(path, "globals.safetensors", name, name, "embed")
        assert e.dtype == "F32", e.dtype
        self.table = np.memmap(path, dtype=np.float32, mode="r", offset=e.offset, shape=tuple(e.shape))

    def gather(self, ids):
        import torch

        idx = ids.cpu().numpy() if hasattr(ids, "cpu") else ids
        return torch.from_numpy(self.table[idx])
