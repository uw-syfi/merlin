"""The P/D hand-off record on the wire (plan 57): plan 56's pd_record (engine/pd_record.py, copied unchanged) laid out
in the bytes of a host arena (service/pd_arena.py), one record per request per core.

    [0, 8)      magic b"QPDWIRE1"
    [8, 16)     header bytes h (little-endian u64)
    [16, 24)    record bytes (u64): HEADER + the aligned arrays
    [24, 32)    reserved (0)
    [32, 32+h)  header: JSON {"meta": pd_record meta, "arrays": [[name, dtype, shape, offset, nbytes], ...]}
    [HEADER, )  the arrays, each at a 64-byte aligned offset from the record start, in `array_specs` order

The header has a fixed reserve (HEADER = 64 KiB: ~150 table rows of ~70 B plus the meta), so a record's size is a pure
function of the producing engine's geometry and the delta (c0, c1): `record_nbytes`, which the torch-free router uses
to size an arena extent before the export runs. `pack` writes a record (arrays of the pd_record schema: torch tensors
or numpy arrays) and refuses one that differs from `array_specs` (the size would be wrong); `unpack` returns zero-copy
torch views of the arena bytes (they stay valid while the extent is held); `check` runs pd_record.check with the layer
lists the record names (correctness smoke S-P1).

`geometry` is the producing engine's record geometry (JSON-able: its QSA pool row shapes, the state pools, kv_shards),
from the engine's pools (`geometry_from_pools`, the pool naming of engine/state.py and pd_export) or an engine's own
`pd_geometry()`. The records themselves come from Engine.export_request (pd_export.export_record, plan 48), which
already applies pd_record's names and zero conventions.

No torch at import (the supervisor imports the size functions).
"""

from __future__ import annotations

import json
import struct

from . import pd_record as PR

MAGIC = b"QPDWIRE1"
PREFIX = 32
HEADER = 64 << 10
ALIGN = 64
ITEMSIZE = {"bfloat16": 2, "float16": 2, "float32": 4, "float8_e4m3fn": 1, "int64": 8, "int32": 4, "uint8": 1, "int16": 2}


def _align(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


# ------------------------------------------------------------------------------------------ geometry
def _dtype_name(dt) -> str:
    s = str(dt)
    return s.split(".")[-1]


STATE_POOLS = ("gdn_conv.", "gdn_ssm.", "ple_conv.")  # the record's state pools (pd_export._state_keys)


def ple_window_rows(ecfg) -> int:
    """The PLE conv pool's rows past the record's state (EngineConfig.ple_window: the previous verify's mtp_k + 1 conv
    inputs; decode_pd.ple_window_*): 0 without it."""
    return ecfg.mtp_k + 1 if getattr(ecfg, "ple_window", False) else 0


def ple_shard_factor(ecfg, hc: int = 4) -> int:
    """Stream-sharding factor of PLE conv state pool over TP ranks (1: replicated; tp: sharded when ple_tp_shard is
    enabled and tp > 1 divides hc). The P/D wire record always carries the full [Ls, hc * H] PLE conv state."""
    tp = int(getattr(ecfg, "tp", 1))
    return tp if getattr(ecfg, "ple_tp_shard", False) and tp > 1 and hc % tp == 0 else 1


def geometry_from_pools(pools: dict, kv_shards: int, ple_window: int = 0, ple_shard: int = 1) -> dict:
    """Record geometry of an engine's pools (engine/state.py names: qsa_cache.L<i> {k, v, comp, raw}, gdn_conv.L<i>,
    gdn_ssm.L<i>, ple_conv.L<i>): per QSA layer the block-row tails and dtypes, the state rows. The record's state is
    STATE_POOLS only (decode G1's gdn_win / gdn_pend pools are rebuilt on import, plan 56); ple_window
    (`ple_window_rows` of the EngineConfig): the PLE pool's extra rows, not in the record (plan 57's j238: a decode with
    G1 and the PLE window reported 145 state entries against the prefill's 73 at ready); ple_shard (`ple_shard_factor`
    of the EngineConfig): stream-sharding factor of a TP-sharded PLE conv pool (wire record stays full width)."""
    kv = []
    for name in pools:
        if name.startswith("qsa_cache.L"):
            L = name[len("qsa_cache.L"):]
            c = pools[name]
            kv.append((L, dict(k=[list(c["k"].shape[1:]), _dtype_name(c["k"].dtype)],
                               v=[list(c["v"].shape[1:]), _dtype_name(c["v"].dtype)],
                               comp=[list(c["comp"].shape[1:]), _dtype_name(c["comp"].dtype)],
                               raw=[[int(c["raw"].shape[2])], _dtype_name(c["raw"].dtype)])))
    main = sorted((x for x in kv if x[0] != "mtp"), key=lambda x: int(x[0]))
    kv = main + [x for x in kv if x[0] == "mtp"]
    state = []
    for name in sorted(pools):
        if name.startswith(STATE_POOLS):  # pd_export._state_slot: gdn_conv.L0 -> record gdn.0.conv
            kind, L = name.split(".", 1)
            sec, field = kind.split("_", 1)
            p = pools[name]
            shape = list(p.shape[1:])
            if sec == "ple":
                shape[0] -= ple_window
                if ple_shard > 1 and len(shape) >= 2:
                    shape[-1] *= ple_shard
            state.append([f"{sec}.{L[1:]}.{field}", shape, _dtype_name(p.dtype)])
    state.sort(key=lambda s: (s[0].split(".")[0], int(s[0].split(".")[1]), s[0]))
    return dict(kv_shards=int(kv_shards), kv_layers=[L for L, _ in kv], kv_rows={L: r for L, r in kv}, state=state)


def geometry(eng) -> dict:
    """The record geometry of an engine (its own pd_geometry() when it has one, else its pools')."""
    g = getattr(eng, "pd_geometry", None)
    if callable(g):
        return g()
    hc = getattr(getattr(eng, "cfg", None), "hc_count", 4)
    f = ple_shard_factor(eng.ecfg, hc)
    if f > 1:
        return geometry_from_pools(eng.state.pools, eng.kv_shards, ple_window_rows(eng.ecfg), ple_shard=f)
    return geometry_from_pools(eng.state.pools, eng.kv_shards, ple_window_rows(eng.ecfg))


def layer_args(geom: dict) -> dict:
    """pd_record.check's layer arguments for records of this geometry."""
    main = [L for L in geom["kv_layers"] if L != "mtp"]
    gdn = sorted({s[0].split(".")[1] for s in geom["state"] if s[0].startswith("gdn.")}, key=int)
    ple = sorted({s[0].split(".")[1] for s in geom["state"] if s[0].startswith("ple.")}, key=int)
    return dict(attn_layers=main, gdn_layers=gdn, ple_layers=ple, mtp="mtp" in geom["kv_layers"])


def array_specs(geom: dict, c0: int, c1: int, tp_rank: int) -> list[tuple[str, str, tuple]]:
    """(name, dtype, shape) of every array of TP rank tp_rank's record of the delta [c0, c1), in wire order."""
    S = geom["kv_shards"]
    shard = tp_rank % S
    nb = len(PR.owned_blocks(c0, c1, shard, S))
    npos = len(PR.open_positions(c1, shard, S))
    out = []
    for L in geom["kv_layers"]:
        r = geom["kv_rows"][L]
        out.append((f"kv.{L}.blocks", "int64", (nb,)))
        for kind in ("k", "v", "comp"):
            out.append((f"kv.{L}.{kind}", r[kind][1], (nb, *r[kind][0])))
        out.append((f"raw.{L}.pos", "int64", (npos,)))
        out.append((f"raw.{L}.keys", r["raw"][1], (npos, *r["raw"][0])))
    for name, shape, dt in geom["state"]:
        out.append((name, dt, tuple(shape)))
    return out


def record_nbytes(geom: dict, c0: int, c1: int, tp_rank: int) -> int:
    n = HEADER
    for _, dt, shape in array_specs(geom, c0, c1, tp_rank):
        n += _align(_numel(shape) * ITEMSIZE[dt])
    return n


def extent_nbytes(geom: dict, c0: int, c1: int, tp: int) -> int:
    """Bytes of one arena extent for a request: the largest of its TP ranks' records (the extent sits at the same
    offset of every arena)."""
    return max(record_nbytes(geom, c0, c1, t) for t in range(tp))


# ------------------------------------------------------------------------------------------ pack / unpack
def _as_bytes_view(a):
    """A contiguous uint8 view of an array (torch tensor or numpy array) and its dtype name."""
    try:
        import torch

        if isinstance(a, torch.Tensor):
            t = a.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            t = t.contiguous().reshape(-1)
            return t.view(torch.uint8), _dtype_name(t.dtype), tuple(a.shape)
    except ImportError:  # pragma: no cover - the ranks always have torch
        pass
    import numpy as np

    x = np.ascontiguousarray(a)
    return x.reshape(-1).view(np.uint8), str(x.dtype), tuple(x.shape)


def pack(buf, offset: int, cap: int, meta: dict, arrays: dict, geom: dict) -> int:
    """Write (meta, arrays) as one record at buf[offset:offset + cap] (buf: a writable buffer, e.g. an arena's
    memoryview). The arrays must be exactly array_specs(geom, c0, c1, tp_rank) (names, dtypes, shapes). Returns the
    record's bytes."""
    import torch

    specs = array_specs(geom, int(meta["c0"]), int(meta["c1"]), int(meta["tp_rank"]))
    if set(arrays) != {s[0] for s in specs}:
        miss = sorted({s[0] for s in specs} - set(arrays))
        extra = sorted(set(arrays) - {s[0] for s in specs})
        raise ValueError(f"record arrays differ from the geometry's: missing {miss[:4]}, extra {extra[:4]}")
    table, total = layout(specs)
    views = []
    for (name, dt, shape), (_, _, _, pos, nb) in zip(specs, table):
        v, have_dt, have_shape = _as_bytes_view(arrays[name])
        if have_dt != dt or tuple(have_shape) != tuple(shape):
            raise ValueError(f"{name}: record array {have_dt} {tuple(have_shape)}, geometry {dt} {tuple(shape)}")
        views.append((pos, nb, v))
    if total > cap:
        raise ValueError(f"record of {total} bytes does not fit its {cap}-byte arena extent")
    head = header_bytes(meta, table)
    out = torch.frombuffer(buf, dtype=torch.uint8, count=total, offset=offset)
    for p, nb, v in views:
        if nb:
            out[p:p + nb].copy_(torch.as_tensor(v) if not isinstance(v, torch.Tensor) else v)
    write_header(out, head, total)
    return total


def layout(specs: list) -> tuple[list, int]:
    """The array table ([name, dtype, shape, offset, nbytes] per array_specs entry, offsets from the record start) and
    the record's bytes."""
    table, pos = [], HEADER
    for name, dt, shape in specs:
        nb = _numel(shape) * ITEMSIZE[dt]
        table.append([name, dt, list(shape), pos, nb])
        pos += _align(nb)
    return table, pos


def header_bytes(meta: dict, table: list) -> bytes:
    head = json.dumps(dict(meta=meta, arrays=table), separators=(",", ":")).encode()
    if PREFIX + len(head) > HEADER:
        raise ValueError(f"record header of {len(head)} bytes exceeds the {HEADER - PREFIX}-byte reserve")
    return head


def write_header(out, head: bytes, total: int) -> None:
    """The header, then the prefix (magic last: a reader sees a record only once its arrays and header are in)."""
    import torch

    out[PREFIX:PREFIX + len(head)].copy_(torch.frombuffer(bytearray(head), dtype=torch.uint8))
    out[:PREFIX].copy_(torch.frombuffer(bytearray(MAGIC + struct.pack("<QQQ", len(head), total, 0)),
                                        dtype=torch.uint8))


def read_header(buf, offset: int) -> tuple[dict, list]:
    """(meta, array table) of the record at offset."""
    pre = bytes(buf[offset:offset + PREFIX])
    if pre[:8] != MAGIC:
        raise ValueError(f"no hand-off record at arena offset {offset} (magic {pre[:8]!r})")
    h, total, _ = struct.unpack("<QQQ", pre[8:])
    head = json.loads(bytes(buf[offset + PREFIX:offset + PREFIX + h]))
    return head["meta"], head["arrays"]


def unpack(buf, offset: int):
    """(meta, {name: tensor}) of the record at offset: zero-copy torch views of buf (valid while the bytes are)."""
    import torch

    meta, table = read_header(buf, offset)
    arrays = {}
    for name, dt, shape, pos, nb in table:
        dtype = getattr(torch, dt)
        n = _numel(shape)
        if n == 0:
            arrays[name] = torch.empty(tuple(shape), dtype=dtype)
            continue
        arrays[name] = torch.frombuffer(buf, dtype=dtype, count=n, offset=offset + pos).view(tuple(shape))
    return meta, arrays


def check(meta: dict, arrays: dict, geom: dict | None = None) -> list[str]:
    """pd_record.check of a record (S-P1): with geom, its layers; else the layers the record's names list."""
    if geom is not None:
        la = layer_args(geom)
    else:
        kv = sorted({n.split(".")[1] for n in arrays if n.startswith("kv.")}, key=lambda L: (L == "mtp", L))
        main = sorted((L for L in kv if L != "mtp"), key=int)
        la = dict(attn_layers=main, mtp="mtp" in kv,
                  gdn_layers=sorted({n.split(".")[1] for n in arrays if n.startswith("gdn.")}, key=int),
                  ple_layers=sorted({n.split(".")[1] for n in arrays if n.startswith("ple.")}, key=int))
    return PR.check(meta, arrays, **la)
